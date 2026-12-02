"""Extensões do hls4ml 1.3 registradas pela API pública (backend.register_pass / register_template /
register_source). Nada no pacote hls4ml instalado é alterado: as mudanças valem só para o processo
que chama ativar() antes da conversão.

1. fusao: junta as ativações nas camadas anteriores, como o FINN faz no streamlining (MVAU com limiares
   e saída já quantizada). A ReLU quantizada vira o tipo de saída da conv: o cast do acumulador para
   ap_ufixed<b,0,AP_RND_CONV,AP_SAT> arredonda e satura (negativo -> 0), que é exatamente o
   quantized_relu. Também saem as ativações que só repetem o tipo (input_quant, que recebe a entrada já
   em ap_ufixed<8,0>, e a linear no fim da dense). Mesma conta, bit a bit; menos blocos e FIFOs de
   b bits por canal em vez do acumulador.
2. dense_mem: a dense em io_stream usa um template próprio (nnet_dense_stream_mem.h) com o vetor de
   entrada em LUTRAM (partição cíclica pelo número de canais do stream) em vez de ARRAY_PARTITION
   complete. Só quando o kernel Resource lê uma entrada por ciclo (reuse_factor >= n_in). Não usado no TCC.
3. umacopia: a dense em io_stream com Strategy Resource guarda o vetor de entrada uma vez, em vez de três
   (nnet_dense_stream_umacopia.h): os kernels Resource do hls4ml 1.3.0 sem o "rewind" no PIPELINE, que fazia
   o Vitis HLS registrar o vetor mais duas vezes dentro do kernel, e com um registrador em cada produto (o
   estágio de pipeline que o registrador do vetor fazia). Qualquer RF, mesma conta e mesma saída; as
   convoluções continuam com o kernel original.

import extensao_hls4ml; extensao_hls4ml.ativar(fusao=True, umacopia=True)
"""

from pathlib import Path

AQUI = Path(__file__).resolve().parent
HEADER = AQUI / "hls4ml_ext" / "nnet_dense_stream_mem.h"
HEADER_UMACOPIA = AQUI / "hls4ml_ext" / "nnet_dense_stream_umacopia.h"

_ativo = set()


def _mesmo_tipo(a, b):
    """Mesmo formato numérico (largura, parte inteira, sinal); arredondamento/saturação não importam."""
    return all(getattr(a, k, None) == getattr(b, k, None) for k in ("width", "integer", "signed"))


def _passo_fusao():
    from hls4ml.model.layers import Activation, Conv1D, Conv2D, Dense, Input as InputLayer
    from hls4ml.model.optimizer import OptimizerPass

    class FundirAtivacao(OptimizerPass):
        def match(self, node):
            if not isinstance(node, Activation) or len(node.inputs) != 1:
                return False
            pai = node.get_input_node(node.inputs[0])
            consumidores = [n for n in node.model.graph.values() if node.inputs[0] in n.inputs]
            if len(consumidores) != 1:
                return False
            p_out = node.get_output_variable().type.precision
            p_in = node.get_input_variable().type.precision
            act = node.get_attr("activation")
            if act == "relu" and isinstance(pai, (Conv1D, Conv2D, Dense)):
                return getattr(p_out, "signed", True) is False  # ReLU quantizada: saída sem sinal
            if act in ("relu", "linear") and isinstance(pai, (InputLayer, Dense, Conv1D, Conv2D)):
                # ativação que não muda o valor: entrada já sem sinal no mesmo formato, ou linear sem cast
                return _mesmo_tipo(p_in, p_out) and (act == "linear" or not p_in.signed)
            return False

        def transform(self, model, node):
            pai = node.get_input_node(node.inputs[0])
            if node.get_attr("activation") == "relu" and not isinstance(pai, InputLayer):
                pai.get_output_variable().type.precision = node.get_output_variable().type.precision
            model.remove_node(node)
            return True

    return FundirAtivacao


def _template_dense_mem():
    from hls4ml.backends.vivado.passes.core_templates import DenseFunctionTemplate

    class DenseMemFunctionTemplate(DenseFunctionTemplate):
        def __init__(self):
            super().__init__()
            self.name = "dense_mem_function_template"
            self.include_header = list(self.include_header) + ["nnet_utils/nnet_dense_stream_mem.h"]
            self.template = self.template.replace("nnet::dense<", "nnet::dense_mem<")

        def match(self, node):
            return (super().match(node) and node.model.config.get_config_value("IOType") == "io_stream"
                    and node.get_attr("strategy") == "resource"
                    and node.get_attr("reuse_factor") >= node.get_attr("n_in"))

    return DenseMemFunctionTemplate


def _template_umacopia():
    from hls4ml.backends.vivado.passes.core_templates import DenseFunctionTemplate

    class DenseUmaCopiaFunctionTemplate(DenseFunctionTemplate):
        def __init__(self):
            super().__init__()
            self.name = "dense_umacopia_function_template"
            self.include_header = list(self.include_header) + ["nnet_utils/nnet_dense_stream_umacopia.h"]
            self.template = self.template.replace("nnet::dense<", "nnet::dense_umacopia<")

        def match(self, node):
            return (super().match(node) and node.model.config.get_config_value("IOType") == "io_stream"
                    and node.get_attr("strategy") == "resource")

    return DenseUmaCopiaFunctionTemplate


def ativar(fusao=False, dense_mem=False, umacopia=False):
    from hls4ml.backends import get_backend

    viv = get_backend("Vivado")  # o Vitis herda os passos e templates do Vivado
    if fusao and "fusao" not in _ativo:
        viv.register_pass("fundir_ativacao", _passo_fusao(), flow="vivado:optimize")
        get_backend("Catapult").register_pass("fundir_ativacao", _passo_fusao(), flow="catapult:optimize")
        _ativo.add("fusao")
    if dense_mem and "dense_mem" not in _ativo:
        for nome in ("Vivado", "Vitis"):
            get_backend(nome).register_source(HEADER)
        viv.register_template(_template_dense_mem())
        _ativo.add("dense_mem")
    if umacopia and "umacopia" not in _ativo:
        for nome in ("Vivado", "Vitis"):
            get_backend(nome).register_source(HEADER_UMACOPIA)
        viv.register_template(_template_umacopia())
        _ativo.add("umacopia")
