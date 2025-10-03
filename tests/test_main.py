import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

# Add the parent directory to the path to allow imports from main
import sys
sys.path.insert(0, '.')

from main import (
    app,
    match_user_symptoms_to_known,
    extract_symptoms_from_sentence,
    helper,
    get_predicted_value,
    symptoms_dict,
    diseases_list
)

# Unit tests for helper functions

def test_match_user_symptoms_to_known():
    user_input = ["runny nose", "sneezing"]
    expected_matches = ['runny_nose', 'continuous_sneezing']
    assert set(match_user_symptoms_to_known(user_input, symptoms_dict.keys())) == set(expected_matches)

def test_match_user_symptoms_to_known_no_match():
    user_input = ["perfectly fine"]
    assert match_user_symptoms_to_known(user_input, symptoms_dict.keys(), threshold=90) == []

def test_extract_symptoms_from_sentence():
    text = "I have a runny nose and a headache"
    expected_symptoms = ['runny_nose', 'headache']
    assert set(extract_symptoms_from_sentence(text, symptoms_dict.keys())) == set(expected_symptoms)

def test_extract_symptoms_from_sentence_no_match():
    text = "I am feeling great today"
    assert extract_symptoms_from_sentence(text, symptoms_dict.keys()) == []

@pytest.fixture
def mock_data():
    description_data = {'Disease': ['Fungal infection'], 'Description': ['An infection caused by a fungus.']}
    precautions_data = {'Disease': ['Fungal infection'], 'Precaution_1': ['Keep clean'], 'Precaution_2': ['Avoid humidity'], 'Precaution_3': ['Use antifungal cream'], 'Precaution_4': ['Consult a doctor']}
    medications_data = {'Disease': ['Fungal infection'], 'Medication': ['Antifungal cream']}
    diets_data = {'Disease': ['Fungal infection'], 'Diet': ['Avoid sugary foods']}
    workout_data = {'disease': ['Fungal infection'], 'workout': ['Cardio']}

    with patch('main.description', pd.DataFrame(description_data)), \
         patch('main.precautions', pd.DataFrame(precautions_data)), \
         patch('main.medications', pd.DataFrame(medications_data)), \
         patch('main.diets', pd.DataFrame(diets_data)), \
         patch('main.workout', pd.DataFrame(workout_data)):
        yield

def test_helper(mock_data):
    dis = 'Fungal infection'
    desc, pre, med, die, wrkout = helper(dis)
    assert desc == 'An infection caused by a fungus.'
    assert [p.tolist() for p in pre] == [['Keep clean', 'Avoid humidity', 'Use antifungal cream', 'Consult a doctor']]
    assert med == ['Antifungal cream']
    assert die == ['Avoid sugary foods']
    assert wrkout.iloc[0] == 'Cardio'

@patch('main.svc')
def test_get_predicted_value(mock_svc):
    mock_svc.predict.return_value = [15]
    patient_symptoms = ['skin_rash', 'itching']
    predicted_disease = get_predicted_value(patient_symptoms)
    mock_svc.predict.assert_called_once()
    expected_vector = np.zeros(len(symptoms_dict))
    expected_vector[symptoms_dict['skin_rash']] = 1
    expected_vector[symptoms_dict['itching']] = 1
    np.testing.assert_array_equal(mock_svc.predict.call_args[0][0], [expected_vector])
    assert predicted_disease == 'Fungal infection'

# Integration tests for Flask routes

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_index_route(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b"<h1>Health Care Advisory System</h1>" in response.data

def test_predict_route_success(client):
    with patch('main.extract_symptoms_from_sentence', return_value=['skin_rash']), \
         patch('main.get_predicted_value', return_value='Fungal infection'), \
         patch('main.helper', return_value=('desc', [['pre1']], ['med1'], ['diet1'], pd.Series(['work1']))):
        response = client.post('/predict', data={'symptoms': 'I have a skin rash'})
        assert response.status_code == 200
        assert b'Your Health Status' in response.data
        assert b'Fungal infection' in response.data

def test_predict_route_no_symptoms(client):
    with patch('main.extract_symptoms_from_sentence', return_value=[]):
        response = client.post('/predict', data={'symptoms': 'I feel great'})
        assert response.status_code == 200
        assert b"<h1>No Symptoms Detected</h1>" in response.data
        assert b"Sorry, we couldn't detect any symptoms." in response.data

def test_predict_route_aids_case(client):
    with patch('main.extract_symptoms_from_sentence', return_value=['some_symptom']), \
         patch('main.get_predicted_value', return_value='AIDS'):
        response = client.post('/predict', data={'symptoms': 'dummy symptoms'})
        assert response.status_code == 200
        assert b"<h1>Health Advisory</h1>" in response.data
        assert b"Based on your symptoms, here are some wellness suggestions:" in response.data
        assert b"AIDS" not in response.data

def test_static_routes(client):
    routes = ['/about', '/contact', '/developer', '/blog']
    for route in routes:
        response = client.get(route)
        assert response.status_code == 200, f"Route {route} failed"