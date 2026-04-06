import json
import ezkl
import os

def main():
    base = os.path.abspath('zkp_artefacts/test')
    model = os.path.join(base, 'network.onnx')
    compiled = os.path.join(base, 'compiled_nohack.ezkl')
    srs_path = os.path.join(base, 'srs.key')
    vk = os.path.join(base, 'vk.key')
    pk = os.path.join(base, 'pk.key')
    witness_path = os.path.join(base, 'witness.json')
    input_path = os.path.join(base, 'input.json')
    settings_path = os.path.join(base, 'settings_nohack.json')
    
    ezkl.gen_settings(model, settings_path)
    ezkl.compile_circuit(model, compiled, settings_path)
    
    print("Writing dummy input...")
    json.dump({'input_data':[[0.5]*111]}, open(input_path,'w'))
    ezkl.gen_witness(input_path, compiled, witness_path)
    
    print("Running Mock...")
    res = ezkl.mock(witness_path, compiled)
    print("Mock:", res)

if __name__ == '__main__':
    main()
