"""Experimentos finais do TCC: hls4ml com o mesmo paralelismo por camada do FINN (t1, SAT-6, xc7z020, 100 MHz,
io_stream, Vitis HLS 2024.2, hls4ml 1.3.0).

Matriz
- Modelo: a ReLU quantizada sempre dentro da conv (extensao_hls4ml.ativar(fusao=True)), como a MVAU com
  limiares do FINN: o tipo da ReLU vira o tipo de saída da conv e a camada de ativação sai do grafo.
- RF por camada: o equivalente ao PE x SIMD do FINN em cada alvo (RF = MW * MH / (PE * SIMD)); quando o exato
  não é válido no hls4ml, o RF válido mais próximo (dados_paper/finn_folding_t1.csv). DA: convs com RF 1.
- Strategy: Resource (tudo), Latency (tudo, inclusive a dense), Mix (convs em Latency, dense em Resource) e
  DA (convs em distributed_arithmetic com RF 1, dense em Resource com o RF do FINN). O DA não depende do alvo
  (RF 1), então tem uma execução por quantização.
- Bits: 4 e 8.
- FIFOs: "finn" (profundidades do final_hw_config.json do FINN, build de 8 bits do alvo 500, convertidas para
  pixels do hls4ml), "busca" (profundidade mínima verificada, ver abaixo) e "padrao" (a profundidade que o
  hls4ml gera, sem nenhuma otimização: a base de comparação).
- Dense: template do hls4ml e "1copia" (extensao_hls4ml.ativar(umacopia=True), sufixo _1copia): o mesmo template
  guardando o vetor de entrada uma vez em vez de três (kernel Resource sem o "rewind" no PIPELINE, e cada produto
  num registrador, o estágio que o registrador do vetor fazia; hls4ml_ext/nnet_dense_stream_umacopia.h). Só muda a
  dense em Resource, então roda em Resource, Mix e DA; em Latency a dense já guarda uma cópia só. Com a FIFO
  mínima, usa as profundidades achadas para o template (a dense lê o stream do mesmo jeito; a cosim confere).

FIFO mínima verificada ("busca"), em três passos automáticos por rede:
1. projetos_opt/<rede>_fifoopt: FifoDepthOptimization do hls4ml (cosim com FIFOs de 100.000 posições e
   profundidade = ocupação máxima medida), csynth e cosim (sem Vivado);
2. busca_fifo.py: busca binária, FIFO por FIFO, na simulação RTL do passo 1 (6 imagens seguidas), da menor
   profundidade com o mesmo intervalo entre imagens e a mesma saída bit a bit (relatorios/busca_fifo.json);
3. projetos/<rede>_fifobusca: síntese completa com essas profundidades.

Cada execução final: conversão -> C (1000 imagens: acurácia e classe igual ao QKeras) -> csynth -> cosim com 3
imagens reais (saída do RTL comparada com a simulação C, bit a bit) -> Vivado synth + opt (utilização total e
por camada, timing, potência vectorless; vivado_metricas.py).

python experimentos.py --listar
python experimentos.py --rodar todos --jobs 5 > logs/experimentos.log 2>&1
python experimentos.py --rodar prj_4b_finn500_Resource_fifofinn
python coletar.py
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AQUI = Path(__file__).resolve().parent
T1 = AQUI  # módulos auxiliares (cnn_base, utils, ...), dataset/ e dados_paper/ ficam nesta pasta
sys.path.insert(0, str(T1))  # cnn_base, utils, vivado_utils, vivado_metricas, cosim_projetos, main

PYTHON = sys.executable
# T1TCC_PROJETOS e T1TCC_LOGS mudam a pasta das execuções finais e dos logs (variante fifofinn_por_caso/)
PROJETOS = Path(os.environ.get("T1TCC_PROJETOS", AQUI / "projetos"))  # execuções finais (fifofinn e fifobusca)
LOGS = Path(os.environ.get("T1TCC_LOGS", AQUI / "logs"))
PROJETOS_OPT = AQUI / "projetos_opt"  # passo 1 da FIFO mínima (otimização do hls4ml)
TEST_PICKLE = T1 / "dataset" / "sat6_test.pkl"
N_TB = 3            # imagens no testbench da cosim: >= 2 (a FIFO rasa só erra da 2ª imagem em diante)
N_ACURACIA = 1000   # imagens na comparação QKeras x hls4ml (simulação C)

# RF por camada (conv1 / conv2 / dense) equivalente ao folding do FINN; entre parênteses, o exato quando não é válido
#   alvo 500:   PE·SIMD 1 / 1 / 2     -> 720 / 160 / 6144 (todos exatos)
#   alvo 5000:  PE·SIMD 12 / 4 / 2    -> 72 (60) / 40 / 6144
#   alvo 50000: PE·SIMD 90 / 20 / 2   -> 9 (8) / 10 (8) / 6144  (4 bits: PE 5 x SIMD 18; 8 bits: PE 10 x SIMD 9)
PERFIS = {
    "finn500": {"conv1": 720, "conv2": 160, "output_dense": 6144},
    "finn5000": {"conv1": 72, "conv2": 40, "output_dense": 6144},
    "finn50000": {"conv1": 9, "conv2": 10, "output_dense": 6144},
}
RF_DA = {"conv1": 1, "conv2": 1, "output_dense": 6144}
ALVO = {"finn500": 500, "finn5000": 5000, "finn50000": 50000}

# Strategy por camada: (convs, dense)
STRATEGIES = {
    "Resource": ("Resource", "Resource"),
    "Latency": ("Latency", "Latency"),
    "Mix": ("Latency", "Resource"),
    "DA": ("distributed_arithmetic", "Resource"),
}

# Profundidades do FINN (build_t1w8, alvo 500, 8 bits: dados_paper/finn_builds_historico) em pixels do hls4ml.
# No FINN cada palavra do stream tem SIMD canais; no hls4ml, um pixel com todos os canais.
#   FIFO 0, entrada -> FMPadding: 868 palavras x 1 canal = 217 pixels. Sem equivalente: no hls4ml a entrada é a
#            porta AXI-Stream do IP (a input_quant, que só repete o tipo, sai junto com a fusão)
#   FIFO 1, FMPadding -> SWG: 4624 palavras x 1 canal / 4 canais = 1156 pixels -> saída da pad1
#   FIFO 2, SWG -> MVAU 0: 576. Sem equivalente: o line buffer (SWG) fica dentro da conv do hls4ml
#   MVAU 0 -> MVAU 1: removida pelo FINN (<= 2 posições) -> 2 na saída da conv1
#   FIFO 5, antes da dense: 32 palavras x SIMD 2 = 64 valores / 8 canais = 8 pixels -> saída da conv2
# Os 3 builds do FINN que existem (alvos 500, ~1000 e ~10000, 8 bits) têm as mesmas FIFOs antes da conv1; o do
# alvo 500 é o único com o mesmo PE/SIMD de um alvo do paper, e é usado em todas as redes.
FIFO_FINN = {"pad1": 1156, "conv1": 2, "conv2": 8}

# Variante: as FIFOs que o FINN escolhe em cada caso (bits x alvo), geradas por finn_fifos/gerar_fifos_finn.py e
# convertidas para pixels por finn_fifos/converter_fifos.py. Ativada por T1TCC_FIFO_FINN=<fifos_hls4ml.json>.
# O DA não tem alvo no FINN: usa as FIFOs do alvo 50000 (o folding mais paralelo).
FIFO_FINN_POR_CASO = (json.loads(Path(os.environ["T1TCC_FIFO_FINN"]).read_text())
                      if os.environ.get("T1TCC_FIFO_FINN") else None)


def fifo_finn(exp):
    if FIFO_FINN_POR_CASO is None:
        return FIFO_FINN
    perfil = "finn50000" if exp["perfil"] == "finnDA" else exp["perfil"]
    return FIFO_FINN_POR_CASO[f"{exp['bits']}_{perfil}"]["fifos"]


def matriz():
    """Execuções finais: dicts com nome, bits, perfil, strategy, fifo e dense."""
    exps = []
    for dense in ("hls4ml", "1copia"):
        for bits in (4, 8):
            for strat in STRATEGIES:
                if dense == "1copia" and strat == "Latency":
                    continue  # dense em Latency: já guarda o vetor uma vez
                for perfil in (["finnDA"] if strat == "DA" else list(PERFIS)):
                    for fifo in ("finn", "busca", "padrao"):
                        exps.append(dict(bits=bits, perfil=perfil, strategy=strat, fifo=fifo, dense=dense))
    for e in exps:
        e["nome"] = nome_de(e)
    return exps


def nome_de(e):
    return f"prj_{e['bits']}b_{e['perfil']}_{e['strategy']}_fifo{e['fifo']}" + ("_1copia" if e["dense"] == "1copia" else "")


def pasta_de(exp):
    return (PROJETOS_OPT if exp["fifo"] == "opt" else PROJETOS) / exp["nome"]


def rf_do(exp):
    return RF_DA if exp["strategy"] == "DA" else PERFIS[exp["perfil"]]


def opt_de(exp):
    """Execução do passo 1 (FIFO otimizada pelo hls4ml) de uma execução fifobusca. A dense 1copia usa a do template."""
    e = dict(exp, fifo="opt", dense="hls4ml")
    e["nome"] = nome_de(e)
    return e


# ---------------------------------------------------------------- uma execução (processo próprio)
def rodar_um(exp, max_threads=2):
    import numpy as np
    import hls4ml
    from qkeras.utils import load_qmodel

    import extensao_hls4ml
    from cnn_base import prepare_input, set_input_precision
    from cosim_projetos import TCL_TEMPLATE, escrever_tb
    from main import apply_max_threads
    from utils import load_pickle_data
    from vivado_metricas import rodar as vivado_extra
    from vivado_utils import add_vivado_timing

    extensao_hls4ml.ativar(fusao=True, umacopia=exp["dense"] == "1copia")
    pasta = pasta_de(exp)
    pasta.mkdir(parents=True, exist_ok=True)
    status = {"exp": exp, "rf": rf_do(exp), "etapas": {}}

    def salvar():
        (pasta / "tcc_status.json").write_text(json.dumps(status, indent=1))

    def etapa(nome, inicio):
        status["etapas"][nome] = round((time.time() - inicio) / 60, 1)
        salvar()

    t = time.time()
    qmodel = load_qmodel(str(AQUI / "models" / f"t1_{exp['bits']}" / "model.h5"))
    X_raw, y = load_pickle_data(str(TEST_PICKLE))
    X = np.ascontiguousarray(prepare_input(X_raw[:N_ACURACIA], qmodel))
    X_tb = X[:N_TB]
    y_tb = qmodel.predict(X_tb, verbose=0)
    tb = pasta / "tb_npy"
    tb.mkdir(exist_ok=True)
    np.save(tb / "x.npy", X_tb)
    np.save(tb / "y.npy", y_tb)

    cfg = hls4ml.utils.config_from_keras_model(qmodel, granularity="name", backend="Vitis", default_reuse_factor=1)
    for camada, rf in rf_do(exp).items():
        cfg["LayerName"][camada]["ReuseFactor"] = int(rf)
    cfg["LayerName"]["output_dense"]["Precision"]["result"] = "fixed<16,6,RND,SAT>"
    set_input_precision(cfg, qmodel)
    s_conv, s_dense = STRATEGIES[exp["strategy"]]
    cfg["Model"]["Strategy"] = s_conv
    for camada in ("conv1", "conv2"):
        cfg["LayerName"][camada]["Strategy"] = s_conv
    cfg["LayerName"]["output_dense"]["Strategy"] = s_dense
    if exp["fifo"] == "opt":
        cfg["Flows"] = ["vitis:fifo_depth_optimization"]

    # com Flows de FIFO, a conversão já roda csynth + cosim de perfilamento (FIFOs de 100.000)
    hls_model = hls4ml.converters.convert_from_keras_model(
        qmodel, hls_config=cfg, output_dir=str(pasta), part="xc7z020clg400-1", clock_period=10,
        io_type="io_stream", backend="Vitis", input_data_tb=str(tb / "x.npy"), output_data_tb=str(tb / "y.npy"))
    status["camadas"] = [f"{n.name}:{n.class_name}:{n.get_attr('strategy', '-')}" for n in hls_model.get_layers()]
    etapa("conversao" + ("_e_perfil_fifo" if exp["fifo"] == "opt" else ""), t)

    if exp["fifo"] == "finn":
        for nome, depth in fifo_finn(exp).items():
            hls_model.output_vars[nome].pragma = ("stream", depth)
    if exp["fifo"] == "busca":
        o = opt_de(exp)
        medidas = json.loads((pasta_de(o) / "tcc_status.json").read_text())["fifo_depths"]
        busca = json.loads((AQUI / "relatorios" / "busca_fifo.json").read_text())[o["nome"]]
        medidas.update(busca["final_camadas"])
        for nome, var in hls_model.output_vars.items():
            if getattr(var, "pragma", None) and var.pragma[0] == "stream" and nome in medidas:
                var.pragma = ("stream", medidas[nome])
    status["fifo_depths"] = {n: int(v.pragma[1]) for n, v in hls_model.output_vars.items()
                             if getattr(v, "pragma", None) and v.pragma[0] == "stream"}

    t = time.time()
    hls_model.compile()
    status["dense_umacopia"] = "nnet::dense_umacopia<" in (pasta / "firmware" / "myproject.cpp").read_text()
    if status["dense_umacopia"] != (exp["dense"] == "1copia"):
        raise RuntimeError(f"dense_umacopia = {status['dense_umacopia']} na dense {exp['dense']}")
    y_hls = hls_model.predict(X)
    y_q = qmodel.predict(X, verbose=0)
    np.save(tb / "y_csim.npy", y_hls[:N_TB])
    status["acuracia"] = {"qkeras": float((y_q.argmax(1) == y[:N_ACURACIA].argmax(1)).mean()),
                          "hls4ml": float((y_hls.argmax(1) == y[:N_ACURACIA].argmax(1)).mean()),
                          "classe_igual": float((y_hls.argmax(1) == y_q.argmax(1)).mean())}
    etapa("compilacao_acuracia", t)

    t = time.time()
    add_vivado_timing(str(pasta))
    apply_max_threads(str(pasta), max_threads)
    hls_model.build(reset=False, csim=False, synth=True, cosim=False, validation=False, export=False,
                    vsynth=False, fifo_opt=False, log_to_stdout=False)
    etapa("csynth", t)

    # cosim com imagens reais e sem forma de onda; a saída do RTL é comparada com a simulação C (bit a bit)
    t = time.time()
    escrever_tb(pasta, X_tb, y_tb)
    (pasta / "cosim_only.tcl").write_text(TCL_TEMPLATE.format(threads=max_threads))
    with open(pasta / "cosim_only.log", "w") as log:
        proc = subprocess.run(["vitis-run", "--tcl", "cosim_only.tcl", "--mode", "hls"], cwd=pasta,
                              stdout=log, stderr=subprocess.STDOUT, timeout=6 * 3600)
    status["cosim"] = "ok" if proc.returncode == 0 else f"erro {proc.returncode}"
    status["saida_rtl"] = comparar_rtl(pasta, y_hls[:N_TB], y_tb)
    etapa("cosim", t)

    if exp["fifo"] != "opt":  # o passo 1 da FIFO mínima não precisa do Vivado
        t = time.time()
        status["vivado"] = vivado_extra(pasta, max_threads, 6 * 3600, True)[1]
        etapa("vivado", t)
    status["fim"] = time.strftime("%Y-%m-%d %H:%M")
    salvar()
    print(json.dumps(status, indent=1))


LSB_SAIDA = 2.0 ** -10  # output_dense result = fixed<16,6>


def comparar_rtl(pasta, y_csim, y_qkeras):
    """Saída da cosim (tb_data/rtl_cosim_results.log) x simulação C do hls4ml, imagem por imagem."""
    import numpy as np

    log = pasta / "tb_data" / "rtl_cosim_results.log"
    if not log.is_file():
        return {"igual_csim": False, "motivo": "sem rtl_cosim_results.log"}
    try:
        y_rtl = np.loadtxt(log, ndmin=2)
    except ValueError as e:  # 'x' do RTL vira texto que não é número
        return {"igual_csim": False, "motivo": f"saída ilegível: {e}"}
    if y_rtl.shape != y_csim.shape:
        return {"igual_csim": False, "motivo": f"formato {y_rtl.shape} x {y_csim.shape}"}
    # o log do testbench imprime 6 algarismos significativos: volta para a grade do LSB da saída
    # (fixed<16,6>: 2^-10) antes de comparar; diferença de 1 LSB já conta como saída errada
    y_rtl = np.round(y_rtl / LSB_SAIDA) * LSB_SAIDA
    por_img = [bool(np.array_equal(a, b)) for a, b in zip(y_rtl, y_csim)]
    return {"igual_csim": all(por_img), "por_imagem": por_img,
            "max_dif": float(np.abs(y_rtl - y_csim).max()),
            "classe_igual_qkeras": int((y_rtl.argmax(1) == y_qkeras.argmax(1)).sum())}


# ---------------------------------------------------------------- orquestração
TRAVA = threading.Lock()


def concluido(exp):
    st = pasta_de(exp) / "tcc_status.json"
    return st.is_file() and '"fim"' in st.read_text()


def lancar(exp, max_threads):
    """Uma execução num processo Python separado (TensorFlow/hls4ml não se dão bem em threads)."""
    log = LOGS / f"{exp['nome']}.log"
    inicio = time.time()
    with open(log, "w") as f:
        proc = subprocess.run([PYTHON, str(AQUI / "experimentos.py"), "--um", exp["nome"],
                               "--max-threads", str(max_threads)], cwd=T1, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{exp['nome']}: código {proc.returncode}, ver logs/{log.name}")
    return f"{(time.time() - inicio) / 60:.1f} min"


def cadeia(exp, max_threads, refazer):
    """fifofinn: uma execução. fifobusca: passo 1 (opt) -> busca na simulação RTL -> síntese final."""
    msgs = []
    if exp["fifo"] == "busca":
        import busca_fifo

        o = opt_de(exp)
        if refazer or not concluido(o):
            msgs.append(f"opt {lancar(o, max_threads)}")
        feitos = json.loads(busca_fifo.SAIDA.read_text()) if busca_fifo.SAIDA.is_file() else {}
        if refazer or o["nome"] not in feitos:
            with open(LOGS / f"busca_{o['nome']}.log", "w") as log:
                r = busca_fifo.buscar(o["nome"], log)
            with TRAVA:
                feitos = json.loads(busca_fifo.SAIDA.read_text()) if busca_fifo.SAIDA.is_file() else {}
                feitos[o["nome"]] = r
                busca_fifo.SAIDA.write_text(json.dumps(feitos, indent=1))
            msgs.append(f"busca {r['minutos']} min: {r['opt']} -> {r['final']}")
    if refazer or not concluido(exp):
        msgs.append(f"síntese {lancar(exp, max_threads)}")
    return "; ".join(msgs) or "já feita"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listar", action="store_true", help="mostra a matriz de experimentos")
    ap.add_argument("--rodar", nargs="+", help="nomes das execuções finais, ou 'todos'")
    ap.add_argument("--um", help=argparse.SUPPRESS)
    ap.add_argument("--jobs", type=int, default=5, help="execuções em paralelo. Padrão: 5")
    ap.add_argument("--max-threads", type=int, default=2, help="threads do Vitis/Vivado por execução. Padrão: 2")
    ap.add_argument("--refazer", action="store_true", help="refaz execuções que já terminaram")
    args = ap.parse_args()
    exps = {e["nome"]: e for e in matriz()}
    for e in list(exps.values()):
        if e["fifo"] == "busca":
            o = opt_de(e)
            exps[o["nome"]] = o

    if args.um:
        os.chdir(T1)  # cnn_base/utils usam caminhos relativos à t1
        rodar_um(exps[args.um], args.max_threads)
        return
    finais = [n for n, e in exps.items() if e["fifo"] != "opt"]
    if args.listar or not args.rodar:
        for n in finais:
            e = exps[n]
            print(f"{n:42s} RF {rf_do(e)}  Strategy convs/dense {STRATEGIES[e['strategy']]}")
        print(f"{len(finais)} execuções finais (+ {len(exps) - len(finais)} do passo 1 da FIFO mínima)")
        return

    nomes = finais if args.rodar == ["todos"] else args.rodar
    # as cadeias da FIFO mínima primeiro (são as mais longas)
    nomes = sorted(nomes, key=lambda n: (exps[n]["fifo"] != "busca", exps[n]["bits"] == 4, n))
    print(f"{len(nomes)} execuções finais, {args.jobs} em paralelo", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        fut = {ex.submit(cadeia, exps[n], args.max_threads, args.refazer): n for n in nomes}
        for f in as_completed(fut):
            n = fut[f]
            try:
                st = f.result()
            except Exception as e:  # noqa: BLE001
                st = f"ERRO {e}"
            print(f"{time.strftime('%m-%d %H:%M')} {n}: {st}", flush=True)


if __name__ == "__main__":
    main()
