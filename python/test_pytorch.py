import numpy as np
import torch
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

def test_pytorch_model(model_path):
    print('--> Loading PyTorch model')
    try:
        model = torch.jit.load(model_path, map_location='cpu')
    except:
        print('Failed to load as TorchScript, trying standard PyTorch...')
        # If it's not TorchScript, try loading as standard model
        # You may need to import your model class
        return
    
    model.eval()
    print('done')

    print('\n--> Running inference tests')
    print('Testing {} samples...'.format(len(states)))
    
    all_outputs = []
    with torch.no_grad():
        for i, state in enumerate(states):
            # Convert to tensor and reshape to [1, 20]
            input_tensor = torch.from_numpy(state.reshape(1, 20))
            
            output = model(input_tensor).numpy()[0]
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

if __name__ == '__main__':
    model_path = '../model/model.pt'
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    test_pytorch_model(model_path)
