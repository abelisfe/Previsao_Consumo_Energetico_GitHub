# -*- coding: utf-8 -*-
"""Testes de seguranca de alinhamento dos novos atributos temporais."""
import unittest
import numpy as np
import pandas as pd
from testar_novos_atributos import criar_atributos_novos


class TestarAtributos(unittest.TestCase):
    def setUp(self):
        self.dados = pd.DataFrame({
            'Appliances': np.arange(20, 40, dtype=float),
            'alvo_10min': np.arange(21, 41, dtype=float),
        })

    def test_numero_linhas_e_alvo_inalterados(self):
        novo, nomes = criar_atributos_novos(self.dados)
        self.assertEqual(len(novo), len(self.dados))
        self.assertTrue(novo['alvo_10min'].equals(self.dados['alvo_10min']))
        self.assertEqual(len(nomes), 12)

    def test_variacao_conhecida(self):
        novo, _ = criar_atributos_novos(self.dados)
        self.assertEqual(float(novo.loc[12, 'variacao_1']), 1.0)
        self.assertEqual(float(novo.loc[12, 'variacao_6']), 6.0)
        self.assertEqual(float(novo.loc[12, 'amplitude_consumo_3']), 2.0)

    def test_nao_utiliza_informacao_futura(self):
        novo1, nomes = criar_atributos_novos(self.dados)
        alterado = self.dados.copy()
        alterado.loc[18:, 'Appliances'] = 99999
        novo2, _ = criar_atributos_novos(alterado)
        pd.testing.assert_frame_equal(novo1.loc[:17, nomes], novo2.loc[:17, nomes])


if __name__ == '__main__':
    unittest.main(verbosity=2)
