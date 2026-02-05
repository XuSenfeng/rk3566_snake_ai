import numpy as np
from rknn.api import RKNN
import sys

# Test data
states = np.array([
    [0.000000, 1.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 1.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000],
    [0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000],
    [0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000],
    [0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000],
    [0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000],
], dtype=np.float32)

expected_outputs = np.array([
    [6.150802, -7.089141, 3.576902],
    [6.787262, 3.055759, 3.133967],
    [6.787262, 3.055759, 3.133967],
    [6.787262, 3.055759, 3.133967],
    [6.787262, 3.055759, 3.133967],
], dtype=np.float32)

def test_rknn_model(rknn_path):
    rknn = RKNN(verbose=True)
    
    print('--> Loading RKNN model')
    ret = rknn.load_rknn(rknn_path)
    if ret != 0:
        print('Load RKNN model failed!')
        return
    print('done')

    print('--> Init runtime environment (simulator mode)')
    # Use simulator mode without physical device
    ret = rknn.init_runtime(target='rk3566', device_id=None)
    if ret != 0:
        print('Warning: Init runtime with device failed, trying simulator mode...')
        # Try CPU simulator mode
        try:
            from rknn.api import RKNNLiteSim
            rknn_sim = RKNNLiteSim()
            print('Using CPU simulator mode')
        except:
            print('Init runtime failed!')
            rknn.release()
            return
    print('done')

    print('\n--> Running inference tests')
    print('Testing {} samples...'.format(len(states)))
    
    all_outputs = []
    for i, state in enumerate(states):
        # Reshape to [1, 20]
        input_data = state.reshape(1, 20)
        
        outputs = rknn.inference(inputs=[input_data])
        output = outputs[0][0]
        all_outputs.append(output)
        
        print(f'\nSample {i}:')
        print(f'  Expected: {expected_outputs[i]}')
        print(f'  Got:      {output}')
        
        # Calculate error
        error = np.abs(output - expected_outputs[i])
        print(f'  Error:    {error}')
        print(f'  Max error: {np.max(error):.6f}')

    print('\n--> Overall statistics')
    all_outputs = np.array(all_outputs)
    total_error = np.abs(all_outputs - expected_outputs)
    print(f'Mean absolute error: {np.mean(total_error):.6f}')
    print(f'Max absolute error: {np.max(total_error):.6f}')
    
    rknn.release()

if __name__ == '__main__':
    rknn_path = '../model/model.rknn'
    if len(sys.argv) > 1:
        rknn_path = sys.argv[1]
    
    test_rknn_model(rknn_path)
