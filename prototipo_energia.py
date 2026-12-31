# -*- coding: utf-8 -*-
"""Projeto IA - Previsao do consumo de eletrodomesticos 10 minutos a frente.

Fonte: UCI Appliances Energy Prediction, Candanedo (2017), CC BY 4.0.
O dataset regista energia em Wh a cada 10 minutos.

Execucao: python prototipo_energia.py
"""

from pathlib import Path
from urllib.request import urlretrieve
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Gera PNG mesmo sem janela grafica.
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).resolve().parent
CSV = PASTA / "energydata_complete.csv"
SAIDA = PASTA / "resultados"
URL = (
    "https://raw.githubusercontent.com/LuisM78/"
    "Appliances-energy-prediction-data/master/energydata_complete.csv"
)


def obter_dados():
    """Abre o CSV original sem alterar o seu conteudo."""
    if not CSV.exists():
        print("Dataset nao encontrado; a descarregar do repositorio do autor...")
        try:
            urlretrieve(URL, CSV)
        except Exception as erro:
            raise RuntimeError(
                "Nao foi possivel descarregar o dataset. Abre "
                "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction "
                "e guarda energydata_complete.csv na pasta do programa. "
                "Detalhe: " + str(erro)
            )

    dados = pd.read_csv(CSV)
    # Evitar confundir um ficheiro de ensaio com o dataset oficial da UCI.
    if len(dados) != 19735 or len(dados.columns) != 29:
        raise ValueError(
            "O CSV nao parece ser o dataset UCI original: "
            + str(len(dados)) + " linhas e " + str(len(dados.columns)) + " colunas. "
            "O original contem 19735 linhas e 29 colunas. "
            "Descarrega o energydata_complete.csv completo da UCI, "
            "substitui o ficheiro de ensaio e executa novamente."
        )
    necessarias = {"date", "Appliances", "T1", "RH_1", "T2", "RH_2", "T_out", "RH_out"}
    em_falta = necessarias.difference(dados.columns)
    if em_falta:
        raise ValueError("Faltam colunas no CSV: " + ", ".join(sorted(em_falta)))
    dados["date"] = pd.to_datetime(dados["date"], errors="coerce")
    dados = dados.dropna(subset=["date", "Appliances"])
    dados = dados.sort_values("date").drop_duplicates(subset=["date"])
    dados = dados.reset_index(drop=True)
    return dados


def preparar_dados(dados):
    """Cada linha em t preve Appliances em t+10min.

    Todos os atributos sao conhecidos em t ou antes, para evitar fuga de dados.
    """
    df = dados.copy()
    delta = df["date"].shift(-1) - df["date"]
    df["alvo_10min"] = df["Appliances"].shift(-1)
    df["hora"] = df["date"].dt.hour
    df["dia_semana"] = df["date"].dt.day_of_week
    df["mes"] = df["date"].dt.month
    df["fim_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["hora_sin"] = np.sin(2 * np.pi * (df["date"].dt.hour * 60 + df["date"].dt.minute) / 1440)
    df["hora_cos"] = np.cos(2 * np.pi * (df["date"].dt.hour * 60 + df["date"].dt.minute) / 1440)

    for atraso in (1, 2, 3, 6, 12):
        df[f"consumo_atraso_{atraso}"] = df["Appliances"].shift(atraso)
    for janela in (3, 6, 12):
        # A linha atual e as anteriores estao disponiveis em t.
        df[f"media_consumo_{janela}"] = df["Appliances"].rolling(janela).mean()

    # Conserva apenas intervalos consecutivos de exatamente 10 minutos.
    df = df.loc[delta == pd.Timedelta(minutes=10)].copy()
    df = df.dropna(subset=["alvo_10min", "consumo_atraso_12"])
    if len(df) < 120:
        raise ValueError("Dados insuficientes para a divisao temporal (minimo 120 linhas).")

    ignorar = {"date", "alvo_10min", "rv1", "rv2"}
    atributos = [c for c in df.columns if c not in ignorar]
    # Usar apenas atributos numericos conhecidos em t.
    atributos = [c for c in atributos if pd.api.types.is_numeric_dtype(df[c])]
    return df, atributos


def metricas(y_real, y_previsto):
    return {
        "MAE_Wh": round(float(mean_absolute_error(y_real, y_previsto)), 3),
        "RMSE_Wh": round(float(np.sqrt(mean_squared_error(y_real, y_previsto))), 3),
        "R2": round(float(r2_score(y_real, y_previsto)), 4),
    }


def criar_modelos():
    ridge = Pipeline([
        ("preencher", SimpleImputer(strategy="median")),
        ("normalizar", StandardScaler()),
        ("modelo", Ridge(alpha=10.0)),
    ])
    floresta = Pipeline([
        ("preencher", SimpleImputer(strategy="median")),
        ("modelo", RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )),
    ])
    return {"Ridge": ridge, "Random Forest": floresta}


def grafico(dados_teste, previsoes):
    """Guarda comparacao no ultimo trecho do conjunto de teste."""
    ultimos = min(220, len(dados_teste))
    datas = dados_teste["date"].iloc[-ultimos:]
    reais = dados_teste["alvo_10min"].iloc[-ultimos:]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(datas, reais, label="Consumo real", linewidth=1.5)
    for nome, valores in previsoes.items():
        ax.plot(datas, valores[-ultimos:], label=nome, linewidth=1.1, alpha=0.85)
    ax.set_title("Previsao da energia consumida nos 10 minutos seguintes (teste)")
    ax.set_ylabel("Consumo (Wh / 10 min)")
    ax.set_xlabel("Instante da previsao")
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_previsoes.png", dpi=160)
    plt.close(fig)


def executar():
    print("=" * 65)
    print("PROTOTIPO - PREVISAO DE CONSUMO ENERGETICO DOMESTICO")
    print("=" * 65)
    dados = obter_dados()
    df, atributos = preparar_dados(dados)
    print(f"Registos originais: {len(dados):,}")
    print(f"Exemplos utilizaveis (t -> t+10 min): {len(df):,}")
    print(f"Atributos utilizados: {len(atributos)}")
    print("Dados confirmados: 19735 linhas / 29 colunas do dataset completo")

    # Corte em ordem cronologica: passado -> futuro.
    n = len(df)
    fim_treino = int(n * 0.70)
    fim_validacao = int(n * 0.85)
    treino = df.iloc[:fim_treino]
    validacao = df.iloc[fim_treino:fim_validacao]
    teste = df.iloc[fim_validacao:]
    print(f"Treino: {len(treino)} | Validacao: {len(validacao)} | Teste: {len(teste)}")

    Xtr, ytr = treino[atributos], treino["alvo_10min"]
    Xval, yval = validacao[atributos], validacao["alvo_10min"]
    Xte, yte = teste[atributos], teste["alvo_10min"]

    modelos = criar_modelos()
    comparacao_val = []
    # A baseline nao usa treino: assume que o proximo consumo e igual ao atual.
    previsao_base_val = validacao["Appliances"].to_numpy()
    comparacao_val.append({"Modelo": "Baseline", **metricas(yval, previsao_base_val)})

    for nome, modelo in modelos.items():
        modelo.fit(Xtr, ytr)
        previsao = modelo.predict(Xval)
        comparacao_val.append({"Modelo": nome, **metricas(yval, previsao)})

    tabela_val = pd.DataFrame(comparacao_val).sort_values("MAE_Wh")
    print("\nVALIDACAO (comparacao inicial, antes do teste final):")
    print(tabela_val.to_string(index=False))
    vencedor = str(tabela_val.iloc[0]["Modelo"])
    print("\nMelhor MAE na validacao:", vencedor)

    # Teste final: previsoes sem refazer escolhas com os dados de teste.
    # Os modelos sao retreinados no historico treino+validacao.
    Xhist = pd.concat([Xtr, Xval])
    yhist = pd.concat([ytr, yval])
    previsoes_teste = {"Baseline": teste["Appliances"].to_numpy()}
    for nome, modelo in criar_modelos().items():
        modelo.fit(Xhist, yhist)
        previsoes_teste[nome] = modelo.predict(Xte)

    tabela_teste = pd.DataFrame([
        {"Modelo": nome, **metricas(yte, previsao)}
        for nome, previsao in previsoes_teste.items()
    ]).sort_values("MAE_Wh")
    print("\nTESTE FINAL (periodo futuro, nao usado na escolha):")
    print(tabela_teste.to_string(index=False))

    SAIDA.mkdir(parents=True, exist_ok=True)
    tabela_val.to_csv(SAIDA / "metricas_validacao.csv", index=False, encoding="utf-8-sig")
    tabela_teste.to_csv(SAIDA / "metricas_teste.csv", index=False, encoding="utf-8-sig")
    tabela_prev = pd.DataFrame({
        "instante_previsao": teste["date"].to_numpy(),
        "real_proximos_10min_Wh": yte.to_numpy(),
        **{nome.replace(" ", "_"): val for nome, val in previsoes_teste.items()},
    })
    tabela_prev.to_csv(SAIDA / "previsoes_teste.csv", index=False, encoding="utf-8-sig")
    grafico(teste, previsoes_teste)

    ultima = len(teste) - 1
    print("\nEXEMPLO NO CONJUNTO DE TESTE:")
    print("Hora da previsao:", teste["date"].iloc[ultima])
    print("Consumo real do intervalo seguinte (Wh):", round(float(yte.iloc[ultima]), 2))
    for nome, previsao in previsoes_teste.items():
        print(f"{nome}: {float(previsao[ultima]):.2f} Wh")
    print("\nFicheiros gerados na pasta 'resultados':")
    print("- metricas_validacao.csv")
    print("- metricas_teste.csv")
    print("- previsoes_teste.csv")
    print("- grafico_previsoes.png")
    print("\nATENCAO: valores preditivos nao garantem o consumo futuro.")
    print("Os resultados pertencem a UMA habitacao e a um periodo historico.")


if __name__ == "__main__":
    try:
        executar()
    except Exception as erro:
        print("\nERRO:", erro)
        sys.exit(1)
