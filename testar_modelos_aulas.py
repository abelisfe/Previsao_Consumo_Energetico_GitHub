# -*- coding: utf-8 -*-
"""Testes de funcionamento sem precisar do CSV completo.
Os dados sao artificiais: NAO utilizar as metricas como resultados do projeto.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from comparar_modelos_aulas import construir_modelos, obter_metricas, treinar_prever
from prototipo_energia import preparar_dados


def testar():
    rng = np.random.RandomState(17)
    n = 190
    datas = pd.date_range('2016-01-01', periods=n, freq='10min')
    a = 70 + 12*np.sin(np.arange(n)/9.0) + rng.normal(0, 3, n)
    exemplo = pd.DataFrame({'date':datas, 'Appliances':a, 'T1':21+rng.normal(0,.5,n),
                            'RH_1':50+rng.normal(0,2,n), 'lights':rng.randint(0,10,n)})
    df, attrs = preparar_dados(exemplo)
    assert len(df)==n-13 and len(attrs)>5
    assert abs(df['alvo_10min'].iloc[0]-exemplo['Appliances'].iloc[13])<1e-8
    X, y = df[attrs],df['alvo_10min']
    modelos=construir_modelos(rapido=True)
    tre, val = next(TimeSeriesSplit(n_splits=3,gap=1).split(X))
    for nome,modelo in modelos.items():
        pre, usados = treinar_prever(nome,modelo,X.iloc[tre],y.iloc[tre],X.iloc[val],True)
        assert len(pre)==len(val) and np.isfinite(pre).all() and usados>0
        assert np.isfinite(obter_metricas(y.iloc[val],pre)['RMSE_Wh'])
        print('OK:',nome)
    print('Testes sinteticos concluidos. Os resultados reais exigem energydata_complete.csv.')

if __name__=='__main__':testar()
