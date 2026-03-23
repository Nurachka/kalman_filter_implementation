import numpy as np
import pandas as pd
import math


class Kalman_filter:
    def __init__(self, X0, P0, R, Q):
        """
        Initializing the kalman filter
        
        :param X0: Initial estimation, [x0,v0]= [0,0]
        :param P0: Initial estimation error covariance matrix, 2x2
        :param R: Measurement noise, 1x1, scalar value
        :param Q: Process noise, 2x2
        """
        self.X0 = X0
        self.P0 = P0
        self.R = R
        self.Q = Q

        self.predicted_states = []

        self.corrected_states = []
        self.corrected_states.append(X0)

        self.P_matrix_predicted = []

        self.P_matrix_corrected = []
        self.P_matrix_corrected.append(P0)

        self.Kalman_gain_matrix = []
        self.measurement_residual = []

        self.previous_step = 0

    def prediction_step(self, A_matrix):
        """
        Mathematical model is used to make a prediction about the system state
        
        :param A_matrix: System matrix
        :param states: The state of the system 
        """
        self.predicted_states = np.matmul(A_matrix, self.corrected_states[self.previous_step])
        self.P_matrix_predicted = np.matmul(
            np.matmul(A_matrix, self.P_matrix_corrected[self.previous_step]), A_matrix.T
        ) + self.Q

        return self.predicted_states, self.P_matrix_predicted

    def correction_step(self, measurements, H_matrix, predicted_state, P_matrix_predicted):
        """
        This function updates our prediction based on the measurements we receive from sensor data
        
        :param measurements: values we receive from sensor:velocity:[0,V]
        :param H_matrix: measurement matrix, 1x2 
        :param predicted_state: x,v, predicted at the step above
        :param P_matrix_predicted: estimation error covariance matrix calculated above
        """
        L_matrix =  np.matmul(np.matmul(
            H_matrix, P_matrix_predicted), H_matrix.T) + self.R 
        
        L_matrix_inverse = np.linalg.inv(L_matrix) # the term in the equation in brackets
        Kalman_gain_matrix = np.matmul(np.matmul(P_matrix_predicted, H_matrix.T), L_matrix_inverse)
        measurement_residual = measurements - np.matmul(H_matrix, predicted_state)
        corrected_states = predicted_state + np.matmul(Kalman_gain_matrix, measurement_residual)

        
        I_matrix = np.identity(2) - np.matmul(Kalman_gain_matrix, H_matrix)
        P_matrix_corrected = np.matmul(I_matrix, P_matrix_predicted)

        self.corrected_states.append(corrected_states)
        self.P_matrix_corrected.append(P_matrix_corrected)
        self.Kalman_gain_matrix.append(Kalman_gain_matrix)
        self.measurement_residual.append(measurement_residual)

        self.previous_step = self.previous_step + 1

        return self.corrected_states


        

