'''
2.6 Actividad 2.6: Depuración del Oráculo (Inspección de Código NumPy)──────────────────────────────────────────────────────────────────────

  A continuación se presenta un intento de programar el oráculo en
  Python. Sin embargo, el programador junior cometió **un grave error
  algorítmico y matemático** en la línea 4 que provocará un colapso en
  la dimensionalidad o un cálculo erróneo.

  ┌────
  │ def paso_rnn_erroneo(x_t, h_prev, W_hx, W_hh, b):
  │     # Línea con error oculto
  │     combinacion = (W_hx * x_t) + (W_hh * h_prev) + b
  │     return np.tanh(combinacion)
  └────

  1. Identifica cuál es el error matemático exacto al usar el operador
     `*' en NumPy para este contexto matricial.
  2. Reescribe la línea de código utilizando la operación correcta
     dictada por el álgebra lineal para transformaciones afines.  
     '''

import numpy as np

def paso_rnn_corregido(x_t, h_prev, W_hx, W_hh, b):
    # Usamos np.dot o el operador @ para multiplicación de matrices
    combinacion = np.dot(W_hx, x_t) + np.dot(W_hh, h_prev) + b
    return np.tanh(combinacion)