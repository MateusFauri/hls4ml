"""Rede t1 da SAT-6 em Brevitas.

Mesma topologia da t1 de ArthurEly/finn (notebooks/sat6_cnn/cnns_classes.py, t1_quantizedCNN):

    entrada 4x32x32 -> QuantIdentity (uint8, x/256)
    conv1   4->20, k3, s2, p1, sem bias -> QuantReLU   (20x16x16)
    conv2  20->8,  k1, s1,     sem bias -> QuantReLU   (8x16x16)
    flatten -> fc 2048->6, sem bias (logits)

Diferença em relação ao notebook do FINN: os quantizadores. Lá os pesos usam escala constante
1/127 e as ativações uma escala float aprendida. O hls4ml só mapeia um nó Quant do QONNX direto
para ap_fixed quando a escala é potência de 2 e o zero-point é 0; com as escalas do FINN a
saída do modelo hls4ml fica errada (testado: tudo zero). Aqui todas as escalas são potência
de 2, então o datapath em hardware é inteiro e bit-exato com o PyTorch, como na versão QKeras
da pasta tensorflow:

    entrada  ap_ufixed<8,0>   escala fixa 2^-8             == uint8
    pesos    ap_fixed<8,k>    escala 2^-n por tensor       == int8 * 2^-n
    relu     ap_ufixed<8,k>   escala 2^-n aprendida        == uint8 * 2^-n
"""

import math

import brevitas.nn as qnn
import torch
import torch.nn as nn
from brevitas.core.scaling import ScalingImplType
from brevitas.quant import Int8WeightPerTensorFixedPoint, Uint8ActPerTensorFixedPoint

IMG_SIZE = 32
NUM_BANDS = 4
N_CLASSES = 6
INPUT_SHAPE = (1, NUM_BANDS, IMG_SIZE, IMG_SIZE)  # NCHW, batch 1 (exportação QONNX)


class InputQuant(Uint8ActPerTensorFixedPoint):
    """uint8 com escala fixa 2^-8: a entrada x/256 em [0, 255/256] passa sem perda."""
    scaling_impl_type = ScalingImplType.CONST
    max_val = 1.0  # limiar fixo 1.0 / 2^8 = escala 2^-8
    bit_width = 8


class WeightQuant(Int8WeightPerTensorFixedPoint):
    """Peso inteiro com sinal, escala 2^-n por tensor (n vem do max |w|, arredondado para cima)."""
    bit_width = None  # cada camada passa weight_bit_width


class ReluQuant(Uint8ActPerTensorFixedPoint):
    """Ativação sem sinal, escala 2^-n aprendida (inicializada pelas estatísticas)."""
    bit_width = None  # cada camada passa bit_width


class T1QuantCNN(nn.Module):
    def __init__(self, bits=8, n_classes=N_CLASSES):
        super().__init__()
        self.bits = bits

        self.input_quant = qnn.QuantIdentity(act_quant=InputQuant, return_quant_tensor=True)

        self.conv1 = qnn.QuantConv2d(
            NUM_BANDS, 20, kernel_size=3, stride=2, padding=1, bias=False,
            weight_quant=WeightQuant, weight_bit_width=bits,
        )
        self.relu1 = qnn.QuantReLU(act_quant=ReluQuant, bit_width=bits, return_quant_tensor=True)

        self.conv2 = qnn.QuantConv2d(
            20, 8, kernel_size=1, stride=1, bias=False,
            weight_quant=WeightQuant, weight_bit_width=bits,
        )
        self.relu2 = qnn.QuantReLU(act_quant=ReluQuant, bit_width=bits, return_quant_tensor=True)

        self.fc1 = qnn.QuantLinear(
            8 * 16 * 16, n_classes, bias=False,
            weight_quant=WeightQuant, weight_bit_width=bits,
        )

    def forward(self, x):
        x = self.input_quant(x)
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = torch.flatten(x, 1)
        return self.fc1(x)


def build_t1(bits=8):
    return T1QuantCNN(bits=bits)


def load_t1(path, bits=8):
    model = build_t1(bits)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def describe_quant(model, x=None):
    """Imprime bits e escala de cada tensor quantizado (confere se tudo é potência de 2)."""
    model.eval()
    acts = {}
    hooks = [getattr(model, n).register_forward_hook(lambda m, i, o, n=n: acts.__setitem__(n, o))
             for n in ("input_quant", "relu1", "relu2")]
    with torch.no_grad():
        model(torch.rand(INPUT_SHAPE) if x is None else x)
        linhas = [("input_quant", "act", acts["input_quant"])]
        linhas += [(n, "weight", getattr(model, n).quant_weight()) for n in ("conv1", "conv2", "fc1")]
        linhas += [(n, "act", acts[n]) for n in ("relu1", "relu2")]
    for h in hooks:
        h.remove()

    out = []
    for name, kind, qt in linhas:
        scale, bw = float(qt.scale.max()), int(qt.bit_width)
        log2 = math.log2(scale)
        po2 = "" if abs(log2 - round(log2)) < 1e-6 else "  (NÃO é potência de 2)"
        print(f"  {name:12s} {kind:6s} bits={bw}  escala={scale:.6g} = 2^{log2:.0f}{po2}")
        out.append((name, kind, scale, bw))
    return out
