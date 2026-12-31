# -*- coding: utf-8 -*-
"""Testes locais do modelo final, sem necessidade do CSV da UCI."""
import unittest
import numpy as np
import pandas as pd
from modelo_final_energia import criar_atributos_temporais, construir_modelo, calcular_metricas


class TestarModeloFinal(unittest.TestCase):
    def setUp(self):
        self.dados = pd.DataFrame({
            'Appliances': np.arange(30, 60, dtype=float),
            'alvo_10min': np.arange(31, 61, dtype=float),
        })

    def test_atributos_sem_futuro(self):
        a, nomes = criar_atributos_temporais(self.dados)
        modificado = self.dados.copy()
        modificado.loc[28:, 'Appliances'] = 99999
        b, _ = criar_atributos_temporais(modificado)
        pd.testing.assert_frame_equal(a.loc[:27, nomes], b.loc[:27, nomes])
        self.assertEqual(len(nomes), 12)

    def test_alvo_e_registos_inalterados(self):
        resultado, _ = criar_atributos_temporais(self.dados)
        self.assertTrue(resultado['alvo_10min'].equals(self.dados['alvo_10min']))
        self.assertEqual(len(resultado), len(self.dados))

    def test_pipeline_e_metricas(self):
        df, attrs = criar_atributos_temporais(self.dados)
        modelo = construir_modelo()
        modelo.fit(df[attrs], df['alvo_10min'])
        y = modelo.predict(df[attrs].iloc[-3:])
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(len(y), 3)
        self.assertEqual(calcular_metricas([1, 2], [1, 2])['RMSE_Wh'], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
