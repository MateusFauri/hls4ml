"""Junta os resultados da matriz final (experimentos.py) e a referência do FINN em relatorios/.

- relatorios/resultados.csv: uma linha por execução final (projetos/*). FPS e latência vêm da cosim (3 imagens
  reais), com o período do Vivado quando o timing não fecha; área, timing e potência vêm do Vivado
  (vivado_extra/, synth_design + opt_design), total e por bloco (conv1, conv2, dense, FIFOs...); energia por
  imagem = potência total / FPS. saida_igual_csim: a saída do RTL é a mesma da simulação C, nas 3 imagens.
- relatorios/fifos.csv: profundidade de cada FIFO em cada execução (FINN, otimização do hls4ml e mínima).
- relatorios/finn_referencia.csv: FINN por bits e alvo. Área do acelerador e FPS na placa (Fig. 6 do
  paper), PE/SIMD por camada reconstruídos (finn_setfolding.py) e latência estimada pelo FINN
  (soma dos ciclos das camadas, como o estimate_network_performance.json). O paper não traz potência.

python coletar.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
T1 = AQUI  # módulos auxiliares (cnn_base, utils, ...), dataset/ e dados_paper/ ficam nesta pasta
sys.path.insert(0, str(T1))

from relatorio import ARQUIVOS, COSIM_RPT, ler, parse_cosim, parse_csynth, parse_timing, parse_vivado  # noqa: E402
from vivado_metricas import resumir  # noqa: E402

CLOCK_NS = 10.0
ALVO = {"finn500": 500, "finn5000": 5000, "finn50000": 50000}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def linha_hls(pasta):
    st = json.loads((pasta / "tcc_status.json").read_text())
    exp = st["exp"]
    sr = st.get("saida_rtl", {})
    r = {"projeto": pasta.name, "bits": exp["bits"], "perfil": exp["perfil"], "alvo": ALVO.get(exp["perfil"]),
         "strategy": exp["strategy"], "fifo": exp["fifo"], "dense": exp["dense"], "concluido": "fim" in st,
         "saida_igual_csim": sr.get("igual_csim"), "saida_por_imagem": sr.get("por_imagem"),
         "saida_max_dif": sr.get("max_dif"), "saida_motivo": sr.get("motivo")}
    r.update({f"rf_{k}": v for k, v in st["rf"].items()})
    r.update({f"fifo_{k}": v for k, v in st.get("fifo_depths", {}).items()})
    r.update({f"acc_{k}": v for k, v in st.get("acuracia", {}).items()})
    r.update({f"min_{k}": v for k, v in st.get("etapas", {}).items()})

    r.update(parse_csynth(ler(pasta / ARQUIVOS["myproject_csynth.rpt"])))
    extra = pasta / "vivado_extra"
    r.update(parse_vivado(ler(extra / "util.rpt")))
    timing = parse_timing(ler(extra / "timing.rpt"), CLOCK_NS)
    r.update(timing)
    if (extra / "power.rpt").is_file():
        r.update(resumir(pasta))

    cosim = parse_cosim(ler(pasta / COSIM_RPT))
    r.update(cosim)
    periodo = max(CLOCK_NS, _f(timing.get("viv_periodo_ns")) or 0)
    n = len((ler(pasta / "tb_data" / "rtl_cosim_results.log") or "").strip().splitlines())
    total, lat0 = _f(cosim.get("cosim_total_cyc")), _f(cosim.get("cosim_lat_min"))
    if total and lat0 and n >= 2:
        ii = (total - lat0) / (n - 1)  # espaçamento entre saídas = throughput real
        r["cosim_ii_efetivo"] = round(ii)
        r["fps"] = 1e9 / (ii * periodo)
        r["latencia_us"] = lat0 * periodo / 1e3
        if r.get("pot_total_w"):
            r["energia_uJ"] = r["pot_total_w"] / r["fps"] * 1e6
    return r


def finn_referencia():
    area = pd.read_csv(T1 / "dados_paper" / "fig6_recursos_finn.csv")
    area = area[(area.topologia == "t1") & area.bits_quant.isin([4, 8])]
    fold = pd.read_csv(T1 / "dados_paper" / "finn_folding_t1.csv")
    linhas = []
    for _, a in area.iterrows():
        f = fold[(fold.bits == a.bits_quant) & (fold.fps_alvo == a.fps_alvo)]
        mv = f[f.MW.notna()].set_index("camada")
        ciclos = int(f.ciclos_finn.sum())  # caminho crítico do FINN (camadas em série, sem sobreposição)
        linha = {"bits": a.bits_quant, "fps_alvo": a.fps_alvo, "fps": a.fps_obtido,
                 "viv_LUT": a.lut_finn, "viv_FF": a.ff_finn, "viv_BRAM_tile": a.bram_finn,
                 "latencia_estimada_us": ciclos * CLOCK_NS / 1e3,
                 "gargalo": f.loc[f.gargalo == True, "camada"].iloc[0]}  # noqa: E712
        for cam, curto in (("conv1 3x3", "conv1"), ("conv2 1x1", "conv2"), ("dense", "dense")):
            linha[f"pe_{curto}"] = int(mv.loc[cam, "PE"])
            linha[f"simd_{curto}"] = int(mv.loc[cam, "SIMD"])
            linha[f"rf_eq_{curto}"] = mv.loc[cam, "rf_equivalente"]
        linhas.append(linha)
    # o único build com rtlsim disponível (8 bits, alvo 500): latência medida 190.032 ciclos
    out = pd.DataFrame(linhas)
    out["latencia_rtlsim_us"] = None
    out.loc[(out.bits == 8) & (out.fps_alvo == 500), "latencia_rtlsim_us"] = 1900.32
    return out


def fifos(pastas):
    """Profundidade de cada FIFO: a usada na execução final e, para fifobusca, a medida pela otimização do hls4ml."""
    busca = AQUI / "relatorios" / "busca_fifo.json"
    busca = json.loads(busca.read_text()) if busca.is_file() else {}
    linhas = []
    for p in pastas:
        st = json.loads((p / "tcc_status.json").read_text())
        exp = st["exp"]
        nome_opt = p.name.replace("_fifobusca", "_fifoopt").replace("_1copia", "")  # a dense 1copia usa a busca do template
        opt = AQUI / "projetos_opt" / nome_opt / "tcc_status.json"
        prof_opt = json.loads(opt.read_text()).get("fifo_depths", {}) if exp["fifo"] == "busca" and opt.is_file() else {}
        b = busca.get(nome_opt, {})
        limite = {b["fifos_rtl"][s]["camada"]: lim for s, lim in b.get("limite", {}).items()} if b else {}
        for camada, prof in st.get("fifo_depths", {}).items():
            linhas.append({"projeto": p.name, "bits": exp["bits"], "perfil": exp["perfil"], "strategy": exp["strategy"],
                           "fifo": exp["fifo"], "dense": exp["dense"], "stream_de": camada, "profundidade": prof,
                           "profundidade_opt_hls4ml": prof_opt.get(camada), "abaixo_do_minimo": limite.get(camada)})
    return pd.DataFrame(linhas)


def main():
    (AQUI / "relatorios").mkdir(exist_ok=True)
    pastas = sorted(p for p in (AQUI / "projetos").glob("prj_*") if (p / "tcc_status.json").is_file())
    # fifofinn: as FIFOs do FINN de cada caso (fifofinn_por_caso/, finn_fifos/) substituem a primeira rodada, que
    # usou as do build de 8 bits no alvo 500 em todos os casos; essa fica em resultados_fifofinn_unico.csv
    por_caso = AQUI / "fifofinn_por_caso" / "projetos"
    trocadas = [p for p in pastas if (por_caso / p.name / "tcc_status.json").is_file()]
    pd.DataFrame([linha_hls(p) for p in trocadas]).to_csv(AQUI / "relatorios" / "resultados_fifofinn_unico.csv",
                                                        index=False)
    pastas = [por_caso / p.name if p in trocadas else p for p in pastas]
    # as da dense 1copia com a FIFO do FINN só existem em fifofinn_por_caso/ (não têm a rodada antiga)
    nomes = {p.name for p in pastas}
    pastas += sorted(q for q in por_caso.glob("prj_*") if (q / "tcc_status.json").is_file() and q.name not in nomes)
    hls = pd.DataFrame([linha_hls(p) for p in pastas])
    hls.to_csv(AQUI / "relatorios" / "resultados.csv", index=False)
    fifos(pastas).to_csv(AQUI / "relatorios" / "fifos.csv", index=False)
    finn = finn_referencia()
    finn.to_csv(AQUI / "relatorios" / "finn_referencia.csv", index=False)
    print(f"{len(hls)} execuções -> relatorios/resultados.csv e fifos.csv; FINN -> relatorios/finn_referencia.csv")
    cols = [c for c in ("projeto", "fps", "latencia_us", "viv_LUT", "viv_FF", "viv_BRAM_tile", "pot_total_w",
                        "energia_uJ", "viv_wns_ns", "saida_igual_csim") if c in hls]
    if len(hls):
        print(hls[cols].to_string(index=False))


if __name__ == "__main__":
    main()
