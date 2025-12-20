import onnxruntime as ort

def test_ebike_model():

    # Load the ONNX model
    model_path = "models/ebike_model.onnx"
    session = ort.InferenceSession(model_path)

    # Prepare a sample input
    input_name = session.get_inputs()[0].name
    sample_input = {
        input_name: [[0.5, 0.2, 0.1, 0.4]]  # Example input data
    }

    # Run inference
    outputs = session.run(None, sample_input)

    # Check the output
    output_name = session.get_outputs()[0].name
    output_data = outputs[0]

    # Assert the output shape and type
    assert output_data.shape == (1, 3)  # Example expected shape
    assert isinstance(output_data, (list, tuple)) or hasattr(output_data, 'shape')  # Check if output is array-like

    print("EBike model test passed.")