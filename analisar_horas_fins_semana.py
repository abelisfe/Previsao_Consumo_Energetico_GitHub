# -*- coding: utf-8 -*-
"""Diagnostico exploratorio do teste historico, por hora e fim de semana.

Usa previsoes JA guardadas. Nao treina nem seleciona modelos.
Copiar este .py e previsoes_teste.csv para a mesma pasta e executar:
py analisar_horas_fins_semana.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parent
FONTE = PASTA / 'resultados' / 'previsoes_teste.csv'
SAIDA = PASTA / 'resultados_analise_temporal'
MODELOS = {'Baseline': 'Baseline', 'Ridge': 'Ridge', 'Random Forest': 'Random_Forest'}


def executar():
    if not FONTE.exists():
        raise FileNotFoundError('Copia previsoes_teste.csv para a mesma pasta deste script.')
    df = pd.read_csv(FONTE)
    colunas = ['instante_previsao', 'real_proximos_10min_Wh'] + list(MODELOS.values())
    if not set(colunas).issubset(df.columns):
        raise ValueError('Faltam colunas: ' + ', '.join(set(colunas) - set(df.columns)))
    df['instante_previsao'] = pd.to_datetime(df['instante_previsao'], errors='raise')
    df['hora'] = df['instante_previsao'].dt.hour
    df['periodo'] = np.where(df['instante_previsao'].dt.day_of_week >= 5, 'Fim de semana', 'Dia util')
    alvo = df['real_proximos_10min_Wh']
    partes = []
    for nome, coluna in MODELOS.items():
        temp = df[['hora', 'periodo']].copy()
        temp['Modelo'] = nome
        temp['erro_abs'] = (alvo - df[coluna]).abs()
        partes.append(temp)
    dados = pd.concat(partes, ignore_index=True)
    por_hora = dados.groupby(['hora', 'Modelo'], as_index=False).agg(N=('erro_abs','size'), MAE_Wh=('erro_abs','mean'))
    por_periodo = dados.groupby(['periodo', 'Modelo'], as_index=False).agg(N=('erro_abs','size'), MAE_Wh=('erro_abs','mean'))
    SAIDA.mkdir(exist_ok=True)
    por_hora.to_csv(SAIDA / 'erros_por_hora.csv', index=False, encoding='utf-8-sig', float_format='%.3f')
    por_periodo.to_csv(SAIDA / 'erros_dia_util_fim_semana.csv', index=False, encoding='utf-8-sig', float_format='%.3f')
    fig, ax = plt.subplots(figsize=(10, 4.7))
    for nome in MODELOS:
        x = por_hora.loc[por_hora['Modelo'] == nome].sort_values('hora')
        ax.plot(x['hora'], x['MAE_Wh'], marker='o', label=nome)
    ax.set(title='Erro absoluto medio por hora da previsao (teste exploratorio)', xlabel='Hora do dia', ylabel='MAE (Wh)')
    ax.set_xticks(range(0,24,2))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(SAIDA / 'grafico_erros_por_hora.png', dpi=160)
    plt.close(fig)
    print('ANALISE EXPLORATORIA POR HORA / FIM DE SEMANA')
    print('Previsoes analisadas:', len(df))
    print('As horas referem-se ao instante da previsao, nao ao instante seguinte.')
    print('\nMAE POR DIA UTIL E FIM DE SEMANA (Wh):')
    print(por_periodo.round(2).to_string(index=False))
    print('\nHORAS DE MAIOR MAE POR MODELO:')
    for nome in MODELOS:
        d = por_hora.loc[por_hora['Modelo'] == nome].nlargest(3,'MAE_Wh')
        print(nome + ': ' + ', '.join(f'{int(r.hora):02d}h ({r.MAE_Wh:.1f} Wh, n={int(r.N)})' for r in d.itertuples()))
    print('\nFicheiros em:', SAIDA)
    print('AVISO: os resultados do teste sao apenas um diagnostico; nao servem para escolher novos parametros.')

if __name__ == '__main__':
    executar()
