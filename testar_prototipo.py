# -*- coding: utf-8 -*-
"""Testes funcionais, usando dados ARTIFICIAIS sem metricas cientificas."""
import unittest
import numpy as np
import pandas as pd
from prototipo_energia import preparar_dados, metricas, criar_modelos

class TestesPrototipo(unittest.TestCase):
    def setUp(self):
        n = 150
        d = pd.date_range('2026-01-01', periods=n, freq='10min')
        self.dados = pd.DataFrame({
            'date': d, 'Appliances': np.arange(n, dtype=float) + 20.0,
            'T1': np.full(n, 21.0), 'RH_1': np.full(n, 44.0),
        })

    def test_alvo_corresponde_ao_instante_seguinte(self):
        df, atributos = preparar_dados(self.dados)
        self.assertEqual(float(df.iloc[0]['Appliances']) + 1,
                         float(df.iloc[0]['alvo_10min']))
        self.assertNotIn('alvo_10min', atributos)
        self.assertNotIn('date', atributos)
        self.assertTrue(len(df) > 100)

    def test_metrica_perfeita(self):
        m = metricas(np.array([1., 2., 3.]), np.array([1., 2., 3.]))
        self.assertEqual(m['MAE_Wh'], 0.0)
        self.assertEqual(m['RMSE_Wh'], 0.0)
        self.assertEqual(m['R2'], 1.0)

    def test_modelos_conseguem_gerar_previsoes(self):
        df, atributos = preparar_dados(self.dados)
        X, y = df[atributos], df['alvo_10min']
        for nome, modelo in criar_modelos().items():
            modelo.fit(X.iloc[:110], y.iloc[:110])
            previsto = modelo.predict(X.iloc[110:])
            self.assertEqual(len(previsto), len(X)-110, nome)
            self.assertTrue(np.isfinite(previsto).all(), nome)

if __name__ == '__main__':
    print('TESTES FUNCIONAIS COM DADOS SINTETICOS: NAO SAO RESULTADOS REAIS DA UCI')
    unittest.main(verbosity=2)
