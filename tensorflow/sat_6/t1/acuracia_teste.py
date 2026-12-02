"""Acurácia no conjunto de teste inteiro do SAT-6 (81.000 imagens) dos modelos t1 de 4 e 8 bits.

Para cada largura: QKeras e o modelo do hls4ml em simulação C (a mesma aritmética do RTL, que foi conferida bit a
bit na cosim), com a dense padrão e com a dense MVAU (extensao_hls4ml). A Strategy e o RF não mudam a conta, então
basta uma configuração (Resource, perfil finn500). Escreve relatorios/acuracia_teste.csv e .json.

python acuracia_teste.py
"""

import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
T1 = AQUI  # módulos auxiliares (cnn_base, utils, ...), dataset/ e dados_paper/ ficam nesta pasta
sys.path.insert(0, str(T1))
sys.path.insert(0, str(AQUI))
TRAB = AQUI / "acuracia_trabalho"
CLASSES = ["Construção", "Solo exposto", "Árvores", "Pastagem", "Estrada", "Água"]


def main():
    import numpy as np
    import pandas as pd
    import hls4ml
    from qkeras.utils import load_qmodel

    import extensao_hls4ml
    import experimentos
    from cnn_base import prepare_input, set_input_precision
    from utils import load_pickle_data

    X_raw, y = load_pickle_data(str(experimentos.TEST_PICKLE))
    rot = y.argmax(1)
    linhas, conf = [], {}

    def registrar(nome, bits, modelo, pred, seg):
        acc = float((pred == rot).mean())
        por_classe = {c: float((pred[rot == k] == k).mean()) for k, c in enumerate(CLASSES)}
        cm = np.zeros((6, 6), int)
        np.add.at(cm, (rot, pred), 1)
        conf[nome] = cm.tolist()
        linhas.append(dict(modelo=nome, bits=bits, implementacao=modelo, n=len(rot), acuracia=acc,
                           acertos=int((pred == rot).sum()), segundos=round(seg, 1),
                           **{f"acc_{c}": v for c, v in por_classe.items()}))
        print(f"{nome}: {acc:.4%} ({int((pred == rot).sum())}/{len(rot)}) em {seg:.0f} s", flush=True)
        return pred

    for bits in (4, 8):
        q = load_qmodel(str(AQUI / "models" / f"t1_{bits}" / "model.h5"))
        X = np.ascontiguousarray(prepare_input(X_raw, q))
        t = time.time()
        p_q = registrar(f"qkeras_{bits}b", bits, "QKeras", q.predict(X, batch_size=2048, verbose=0).argmax(1), time.time() - t)

        for dense in ("hls4ml",):
            extensao_hls4ml.ativar(fusao=True)
            cfg = hls4ml.utils.config_from_keras_model(q, granularity="name", backend="Vitis", default_reuse_factor=1)
            for camada, rf in experimentos.PERFIS["finn500"].items():
                cfg["LayerName"][camada]["ReuseFactor"] = int(rf)
            cfg["LayerName"]["output_dense"]["Precision"]["result"] = "fixed<16,6,RND,SAT>"
            set_input_precision(cfg, q)
            cfg["Model"]["Strategy"] = "Resource"
            for camada in ("conv1", "conv2", "output_dense"):
                cfg["LayerName"][camada]["Strategy"] = "Resource"
            h = hls4ml.converters.convert_from_keras_model(
                q, hls_config=cfg, output_dir=str(TRAB / f"t1_{bits}b_{dense}"), part="xc7z020clg400-1",
                clock_period=10, io_type="io_stream", backend="Vitis")
            h.compile()
            t = time.time()
            p_h = registrar(f"hls4ml_{bits}b_{dense}", bits, f"hls4ml (C, dense {dense})", h.predict(X).argmax(1),
                            time.time() - t)
            linhas[-1]["classe_igual_qkeras"] = float((p_h == p_q).mean())
            print(f"   classe igual ao QKeras: {(p_h == p_q).mean():.4%}", flush=True)

    rel = AQUI / "relatorios"
    pd.DataFrame(linhas).to_csv(rel / "acuracia_teste.csv", index=False)
    (rel / "acuracia_teste.json").write_text(json.dumps({"classes": CLASSES, "linhas": linhas, "confusao": conf},
                                                       indent=1, ensure_ascii=False))
    print("relatorios/acuracia_teste.csv")


if __name__ == "__main__":
    main()
