"""
¿Cada código lleva su etiqueta? Se compara con la Tabla 1 de Grömping (2019): qué
porcentaje de los 300 malos y de los 700 buenos tiene cada valor.

    python -m pytest
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROYECTO = Path(__file__).resolve().parent.parent
espec = importlib.util.spec_from_file_location('etl', PROYECTO / 'etl_pipeline.py')
etl = importlib.util.module_from_spec(espec)
espec.loader.exec_module(etl)

UNO = 0.15  # un préstamo de 700: los dos archivos difieren en uno, en Vivienda

TABLA_1 = {  # (% de los malos, % de los buenos)
    'Status_Cuenta': {
        'Sin cuenta corriente': (45.00, 19.86),
        '< 0 DM (Sobregiro)': (35.00, 23.43),
        '0 - 200 DM (Bajo balance)': (4.67, 7.00),
        '>= 200 DM (Buen balance)': (15.33, 49.71),
    },
    'Historial_Crediticio': {
        'Retraso en pagos pasados': (8.33, 2.14),
        'Cuenta crítica / créditos en otros bancos': (9.33, 3.00),
        'Sin créditos / todos pagados': (56.33, 51.57),
        'Créditos existentes pagados puntualmente': (9.33, 8.57),
        'Todos créditos pagados en este banco': (16.67, 34.71),
    },
    'Proposito': {
        'Otros': (29.67, 20.71),
        'Auto (Nuevo)': (5.67, 12.29),
        'Auto (Usado)': (19.33, 17.57),
        'Muebles/Equipamiento': (20.67, 31.14),
        'Radio/Televisión': (1.33, 1.14),
        'Electrodomésticos': (2.67, 2.00),
        'Reparaciones': (7.33, 4.00),
        'Vacaciones': (0.33, 1.14),
        'Recapacitación': (11.33, 9.00),
        'Negocio': (1.67, 1.00),
    },
    'Vivienda': {
        'Gratuita': (23.33, 15.57),
        'Alquiler': (62.00, 75.43),
        'Propia': (14.67, 9.00),
    },
    'Propiedad': {
        'Sin propiedad o desconocida': (20.00, 31.71),
        'Auto u otros bienes': (23.67, 23.00),
        'Seguro de vida / Ahorro para vivienda': (34.00, 32.86),
        'Bienes raíces': (22.33, 12.43),
    },
}


@pytest.fixture(scope='module')
def prestamos():
    return etl.cargar_y_decodificar(PROYECTO / 'data' / 'raw' / 'german_credit.data')


@pytest.mark.parametrize('columna', TABLA_1)
def test_las_etiquetas_coinciden_con_la_tabla_corregida(prestamos, columna):
    reparto = pd.crosstab(prestamos[columna], prestamos['Riesgo'], normalize='columns') * 100
    assert set(reparto.index) == set(TABLA_1[columna])
    for etiqueta, (malos, buenos) in TABLA_1[columna].items():
        assert reparto.loc[etiqueta, 'Bad'] == pytest.approx(malos, abs=UNO), etiqueta
        assert reparto.loc[etiqueta, 'Good'] == pytest.approx(buenos, abs=UNO), etiqueta


def test_no_hay_prestamos_para_educacion(prestamos):
    assert 'Educación' not in set(prestamos['Proposito'])


def test_el_puntaje_separa_mejor_que_una_moneda():
    """0,5 es tirar una moneda. Con las etiquetas equivocadas daba 0,47."""
    datos = pd.read_csv(PROYECTO / 'data' / 'processed' / 'Tabla_Completa.csv')
    buenos = datos.loc[datos['Riesgo'] == 'Good', 'Score_Cliente'].to_numpy()
    malos = datos.loc[datos['Riesgo'] == 'Bad', 'Score_Cliente'].to_numpy()
    gana = (buenos[:, None] > malos).mean() + (buenos[:, None] == malos).mean() / 2
    assert gana > 0.65
    assert np.isclose(gana, 0.69, atol=0.01)
