"""Reproduz o SetFolding do FINN (fork ArthurEly/finn, src/finn/transformation/fpgadataflow/set_folding.py)
para a t1 da SAT-6, a partir dos ONNX de hardware do repositório (PE = SIMD = 1, antes do folding).

Mesma configuração dos builds do paper (notebook 2.cnv_hardware_generator.ipynb, builds_pynq):
synth_clk_period_ns = 10, mvau_wwidth_max = 80, two_pass_relaxation = True (padrão) e,
opcionalmente, o folding.json do notebook ({"MVAU_hls_2": {"SIMD": 2}}) aplicado depois.

Os ONNX (notebooks/sat6_cnn/hardware_onnxs do fork) estão em dados_paper/finn_onnx/. O FPS
estimado bate com o medido na placa nos 9 casos (t1w2/w4/w8 x alvo 500/5000/50000) só com o
folding.json, que força SIMD 2 na dense (MVAU_hls_2): é ela que limita o alvo 50000 a 16.271 FPS.

RF equivalente no hls4ml = mesmo número de multiplicadores = MW * MH / (PE * SIMD).

python finn_setfolding.py                       # imprime o folding de cada caso
python finn_setfolding.py --csv dados_paper/finn_folding_t1.csv
"""
import sys
import onnx
from onnx import helper


def divisors(n):
    return [x for x in range(1, n + 1) if n % x == 0]


class No:
    def __init__(self, n):
        self.op = n.op_type
        self.a = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        self.a = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in self.a.items()}
        self.a.setdefault("numInputVectors", 1)

    def __getitem__(self, k):
        return self.a[k]

    def __setitem__(self, k, v):
        self.a[k] = v

    def bits_w(self):
        return int("".join(c for c in self.a["weightDataType"] if c.isdigit()))

    def cycles(self):
        a = self.a
        if self.op == "MVAU":
            nv = a["numInputVectors"]
            nv = 1 if isinstance(nv, int) and nv == 1 else (eval("*".join(map(str, nv))) if not isinstance(nv, int) else nv)
            return int((a["MH"] / a["PE"]) * (a["MW"] / a["SIMD"]) * nv)
        if self.op == "ConvolutionInputGenerator":  # _hls, 2D
            ch, simd = a["IFMChannels"], a["SIMD"]
            kh, kw = a["ConvKernelDim"]
            ih, iw = a["IFMDim"]
            oh, ow = a["OFMDim"]
            sh, sw = a["Stride"]
            dh, _ = a["Dilation"]
            wr = ow * kw * kh * (ch / simd)
            rd = sw * iw * (ch / simd)
            return int(iw * kh * dh * (ch / simd) + oh * max(wr, rd))
        if self.op == "FMPadding":
            ih, iw = a["ImgDim"]
            p = a["Padding"]
            return int((a["NumChannels"] / a["SIMD"]) * (ih + p[0] + p[2]) * (iw + p[1] + p[3]))
        if self.op == "LabelSelect":
            return int(a["Labels"] / a["PE"])
        raise ValueError(self.op)


def otimiza(no, maximo, attr, alvo):
    no[attr] = 1
    for v in divisors(maximo):
        no[attr] = v
        if no.cycles() < alvo:
            break


def set_folding(nos, alvo, wwidth_max, dois_passos=True):
    for no in nos:
        if no.op == "MVAU":
            no["PE"], no["SIMD"] = 1, 1
            for s in divisors(no["MW"]):
                ant = no["SIMD"]
                no["SIMD"] = s
                if no.cycles() < alvo:
                    break
                if no.bits_w() * no["SIMD"] > wwidth_max:
                    no["SIMD"] = ant
                    break
            otimiza(no, no["MH"], "PE", alvo)
        elif no.op == "LabelSelect":
            otimiza(no, no["Labels"], "PE", alvo)
        elif no.op == "ConvolutionInputGenerator":
            otimiza(no, no["IFMChannels"], "SIMD", alvo)
        elif no.op == "FMPadding":
            otimiza(no, no["NumChannels"], "SIMD", alvo)
    pior = max(n.cycles() for n in nos)
    if dois_passos and pior > alvo:
        set_folding(nos, pior, wwidth_max, dois_passos=False)


def nomes(nos):
    """Nomes depois de GiveUniqueNodeNames + specialize_layers (hls)."""
    cont, out = {}, []
    for n in nos:
        base = {"FMPadding": "FMPadding_hls", "ConvolutionInputGenerator": "ConvolutionInputGenerator_hls",
                "MVAU": "MVAU_hls", "LabelSelect": "LabelSelect_hls"}[n.op]
        out.append(f"{base}_{cont.get(base, 0)}")
        cont[base] = cont.get(base, 0) + 1
    return out


CAMADA = {"FMPadding_hls_0": "pad", "ConvolutionInputGenerator_hls_0": "swg conv1", "MVAU_hls_0": "conv1 3x3",
          "MVAU_hls_1": "conv2 1x1", "MVAU_hls_2": "dense", "LabelSelect_hls_0": "top-1"}
MEDIDO = {(2, 500): 543, (2, 5000): 6513, (2, 50000): 16274, (4, 500): 543, (4, 5000): 6512, (4, 50000): 16271,
          (8, 500): 543, (8, 5000): 6511, (8, 50000): 16271}

VALIDOS = {"conv1 3x3": [1, 2, 3, 4, 6, 9, 12, 18, 36, 72, 144, 180, 360, 720],  # Vitis get_valid_reuse_factors
           "conv2 1x1": [1, 2, 4, 5, 10, 20, 40, 80, 160],
           "dense": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 12288]}


def tabela(pasta):
    """Linhas do CSV: folding do FINN (com folding.json) e RF equivalente no hls4ml por camada."""
    linhas = []
    for bits in (2, 4, 8):
        for fps in (500, 5000, 50000):
            m = onnx.load(f"{pasta}/sat6-cnn-t1w{bits}.onnx")
            nos = [No(n) for n in m.graph.node]
            set_folding(nos, int(1e8 / fps), 80)
            nm = nomes(nos)
            nos[nm.index("MVAU_hls_2")]["SIMD"] = 2
            gargalo = max(n.cycles() for n in nos)
            for k, n in zip(nm, nos):
                l = {"bits": bits, "fps_alvo": fps, "fps_medido": MEDIDO[(bits, fps)], "fps_estimado": round(1e8 / gargalo),
                     "no_finn": k, "camada": CAMADA[k], "PE": n.a.get("PE", ""), "SIMD": n.a.get("SIMD", ""),
                     "ciclos_finn": n.cycles(), "gargalo": n.cycles() == gargalo}
                if n.op == "MVAU":
                    macs = n["MW"] * n["MH"]
                    rf = macs / (n["PE"] * n["SIMD"])
                    v = VALIDOS[CAMADA[k]]
                    l.update(MW=n["MW"], MH=n["MH"], multiplicadores=n["PE"] * n["SIMD"], rf_equivalente=rf,
                             rf_valido_abaixo=max(x for x in v if x <= rf), rf_valido_acima=min(x for x in v if x >= rf))
                linhas.append(l)
    return linhas


if __name__ == "__main__":
    import os
    pasta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados_paper", "finn_onnx")
    if "--csv" in sys.argv:
        import csv
        linhas = tabela(pasta)
        campos = list(dict.fromkeys(k for l in linhas for k in l))
        with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as f:
            w = csv.DictWriter(f, campos)
            w.writeheader()
            w.writerows(linhas)
        print(f"{len(linhas)} linhas -> {sys.argv[sys.argv.index('--csv') + 1]}")
        sys.exit()
    for bits in (2, 4, 8):
        for fps in (500, 5000, 50000):
            for override in (False, True):
                m = onnx.load(f"{pasta}/sat6-cnn-t1w{bits}.onnx")
                nos = [No(n) for n in m.graph.node]
                set_folding(nos, int(1e8 / fps), 80)
                nm = nomes(nos)
                if override:  # folding.json do notebook, aplicado em step_apply_folding_config
                    nos[nm.index("MVAU_hls_2")]["SIMD"] = 2
                cyc = [n.cycles() for n in nos]
                print(f"t1w{bits} alvo {fps:>5} {'folding.json' if override else 'só SetFolding':13}: "
                      f"FPS estimado {1e8 / max(cyc):8.0f} (medido {MEDIDO[(bits, fps)]:>5})  " +
                      "  ".join(f"{CAMADA[k]}[" + ",".join(f"{a}={n[a]}" for a in ("PE", "SIMD") if a in n.a) +
                                f"]={c}" for k, n, c in zip(nm, nos, cyc)))
