# -*- coding: utf-8 -*-
"""Comparacao temporal de configuracoes + importancia de atributos.

Analisa apenas os primeiros 85% dos dados originais (treino + validacao).
Nao abre o conjunto final de 15% nem o ficheiro previsoes_teste.csv.
Requer prototipo_energia.py e energydata_complete.csv na mesma pasta.
Executar: py validar_modelos_e_atributos.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from prototipo_energia import obter_dados, preparar_dados

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / 'resultados_validacao_temporal'


def modelos():
    return {
        'Ridge alpha=10': Pipeline([
            ('preencher', SimpleImputer(strategy='median')),
            ('normalizar', StandardScaler()),
            ('modelo', Ridge(alpha=10.0))
        ]),
        'Ridge alpha=100': Pipeline([
            ('preencher', SimpleImputer(strategy='median')),
            ('normalizar', StandardScaler()),
            ('modelo', Ridge(alpha=100.0))
        ]),
        'RF original (folha=3)': Pipeline([
            ('preencher', SimpleImputer(strategy='median')),
            ('modelo', RandomForestRegressor(n_estimators=80,max_depth=16,min_samples_leaf=3,random_state=42,n_jobs=-1))
        ]),
        'RF ajustado (folha=10)': Pipeline([
            ('preencher', SimpleImputer(strategy='median')),
            ('modelo', RandomForestRegressor(n_estimators=80,max_depth=16,min_samples_leaf=10,random_state=42,n_jobs=-1))
        ])
    }


def executar():
    df, cols = preparar_dados(obter_dados())
    # O bloco final de teste nao e consultado, nem para a selecao dos modelos.
    df = df.iloc[:int(len(df)*0.85)].copy()
    X, y = df[cols], df['alvo_10min']
    folds = TimeSeriesSplit(n_splits=3)
    registos = []
    print('VALIDACAO TEMPORAL: 3 JANELAS, SO PRIMEIROS 85% DOS DADOS')
    for k,(itr,ival) in enumerate(folds.split(X),1):
        a,b=X.iloc[itr],X.iloc[ival]
        ya,yb=y.iloc[itr],y.iloc[ival]
        base=df['Appliances'].iloc[ival].to_numpy()
        candidatos={'Baseline':None, **modelos()}
        for nome,modelo in candidatos.items():
            if modelo is None:
                pred=base
            else:
                modelo.fit(a,ya)
                pred=modelo.predict(b)
            resultado={'Janela':k,'Modelo':nome,'N_treino':len(a),'N_validacao':len(b),
                'MAE_Wh':float(mean_absolute_error(yb,pred)),
                'RMSE_Wh':float(np.sqrt(mean_squared_error(yb,pred))),
                'R2':float(r2_score(yb,pred))}
            registos.append(resultado)
            print(f'Janela {k} | {nome:<26} | MAE {resultado["MAE_Wh"]:.2f} | RMSE {resultado["RMSE_Wh"]:.2f}')
    resultados = pd.DataFrame(registos)
    resumo=resultados.groupby('Modelo',as_index=False)[['MAE_Wh','RMSE_Wh','R2']].mean().sort_values('RMSE_Wh')
    SAIDA.mkdir(exist_ok=True)
    resultados.to_csv(SAIDA/'metricas_por_janela.csv',index=False,encoding='utf-8-sig',float_format='%.4f')
    resumo.to_csv(SAIDA/'medias_validacao_temporal.csv',index=False,encoding='utf-8-sig',float_format='%.4f')
    print('\nMEDIAS DAS 3 JANELAS (nao sao resultados do teste final):')
    print(resumo.round(3).to_string(index=False))

    # Interpretabilidade: permutar um atributo de cada vez num periodo de validacao.
    # Usa o penultimo bloco dos 85% iniciais. Nao usa o teste final de 15%.
    tr,va=list(TimeSeriesSplit(n_splits=3).split(X))[-1]
    modelo=modelos()['RF ajustado (folha=10)']
    modelo.fit(X.iloc[tr],y.iloc[tr])
    xval=X.iloc[va].tail(min(800,len(va)))
    yval=y.iloc[va].tail(min(800,len(va)))
    # A descida da qualidade ao permutar indica influencia preditiva, nao causalidade.
    score=make_scorer(mean_absolute_error,greater_is_better=False)
    imp=permutation_importance(modelo,xval,yval,scoring=score,n_repeats=2,random_state=42,n_jobs=1)
    importancias=pd.DataFrame({'Atributo':cols,'Aumento_MAE_Wh':imp.importances_mean,'Desvio':imp.importances_std}).sort_values('Aumento_MAE_Wh',ascending=False)
    importancias.to_csv(SAIDA/'importancia_atributos.csv',index=False,encoding='utf-8-sig',float_format='%.4f')
    fig,ax=plt.subplots(figsize=(9,5.3))
    top=importancias.head(12).iloc[::-1]
    ax.barh(top['Atributo'],top['Aumento_MAE_Wh'])
    ax.set(xlabel='Aumento do MAE ao baralhar a variavel (Wh)',title='Importancia de atributos por permutacao - validacao')
    ax.grid(axis='x',alpha=0.2)
    fig.tight_layout()
    fig.savefig(SAIDA/'grafico_importancia_atributos.png',dpi=150)
    plt.close(fig)
    print('\nTOP 10 ATRIBUTOS, IMPORTANCIA POR PERMUTACAO:')
    print(importancias.head(10).round(3).to_string(index=False))
    print('\nFicheiros gerados em', SAIDA)
    print('NOTA: importancia nao significa relacao causal; atributos correlacionados podem diluir resultados.')
    print('NOTA: nenhum parametro foi escolhido com os 15% finais de teste.')

if __name__=='__main__':
    executar()
