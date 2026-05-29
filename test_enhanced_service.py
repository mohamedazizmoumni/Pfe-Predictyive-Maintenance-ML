"""
Integration test for enhanced ML service.

Tests all capabilities:
- RUL prediction
- Anomaly detection
- Failure classification
- Risk assessment
- Explainable AI
"""

import requests
import json
from datetime import datetime
from typing import Dict, List

BASE_URL = "http://localhost:8000"


def print_section(title: str):
    """Print formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def test_health():
    """Test health endpoint."""
    print_section("Testing Health Endpoint")
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'UP'
    assert data['modelLoaded'] == True
    assert data['anomalyDetectorReady'] == True
    
    print("✅ Health check passed")


def test_model_info():
    """Test model info endpoint."""
    print_section("Testing Model Info Endpoint")
    
    response = requests.get(f"{BASE_URL}/model-info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    assert response.status_code == 200
    data = response.json()
    assert 'version' in data
    assert 'capabilities' in data
    assert len(data['capabilities']) > 0
    
    print("✅ Model info check passed")


def test_capabilities():
    """Test capabilities endpoint."""
    print_section("Testing Capabilities Endpoint")
    
    response = requests.get(f"{BASE_URL}/capabilities")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    assert response.status_code == 200
    data = response.json()
    assert 'capabilities' in data
    assert 'rul_prediction' in data['capabilities']
    assert 'anomaly_detection' in data['capabilities']
    assert 'failure_classification' in data['capabilities']
    
    print("✅ Capabilities check passed")


def create_test_telemetry(scenario: str) -> Dict:
    """Create test telemetry for different scenarios."""
    
    base_telemetry = {
        "machineId": 1,
        "timestamp": datetime.now().isoformat(),
        "loadFactor": 0.75,
        "operatingSpeed": 2500,
        "ambientTemperature": 25.0,
        "temperature": 50.0,
        "vibration": 0.3,
        "powerConsumption": 150.0,
        "pressure": 100.0,
        "current": 50.0,
        "voltage": 220.0,
        "acousticEmission": 0.3,
        "rotationSpeed": 2500,
        "efficiency": 0.95,
        "bearingWear": 0.2,
        "thermalStress": 0.2,
        "lubricationLevel": 0.9,
        "fatigueIndex": 0.2,
        "efficiencyScore": 0.95,
        "health": 0.9,
        "riskScore": 0.1,
        "remainingUsefulLife": 180.0
    }
    
    scenarios = {
        "normal": base_telemetry,
        
        "bearing_failure": {
            **base_telemetry,
            "bearingWear": 0.85,
            "vibration": 0.75,
            "temperature": 70.0,
            "efficiency": 0.65,
            "health": 0.35,
            "remainingUsefulLife": 45.0
        },
        
        "thermal_failure": {
            **base_telemetry,
            "thermalStress": 0.82,
            "temperature": 78.0,
            "bearingWear": 0.55,
            "efficiency": 0.70,
            "health": 0.40,
            "remainingUsefulLife": 55.0
        },
        
        "lubrication_failure": {
            **base_telemetry,
            "lubricationLevel": 0.15,
            "bearingWear": 0.75,
            "vibration": 0.68,
            "temperature": 68.0,
            "efficiency": 0.68,
            "health": 0.38,
            "remainingUsefulLife": 50.0
        },
        
        "critical": {
            **base_telemetry,
            "bearingWear": 0.92,
            "thermalStress": 0.88,
            "lubricationLevel": 0.12,
            "fatigueIndex": 0.85,
            "vibration": 0.85,
            "temperature": 82.0,
            "efficiency": 0.55,
            "health": 0.18,
            "remainingUsefulLife": 15.0
        },
        
        "accelerated_degradation": {
            **base_telemetry,
            "bearingWear": 0.68,
            "thermalStress": 0.62,
            "vibration": 0.58,
            "temperature": 65.0,
            "efficiency": 0.75,
            "health": 0.52,
            "remainingUsefulLife": 75.0
        }
    }
    
    return scenarios.get(scenario, base_telemetry)


def test_single_prediction(scenario: str):
    """Test single prediction endpoint."""
    print_section(f"Testing Single Prediction: {scenario.upper()}")
    
    telemetry = create_test_telemetry(scenario)
    
    response = requests.post(
        f"{BASE_URL}/predict/single",
        json=telemetry,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        
        print(f"\n📊 Prediction Results:")
        print(f"   Machine ID: {data['machineId']}")
        print(f"   Predicted RUL: {data['predictedRUL']:.1f} cycles")
        print(f"   Risk Level: {data['riskLevel']}")
        print(f"   Failure Type: {data['predictedFailureType']}")
        print(f"   Anomaly Probability: {data['anomalyProbability']:.2%}")
        print(f"   Failure Probability: {data['failureProbability']:.2%}")
        print(f"   Anomaly Type: {data['anomalyType']}")
        print(f"   Severity: {data['severity']:.2%}")
        print(f"   Confidence: {data['confidenceScore']:.2%}")
        print(f"   Immediate Action Required: {data['requiresImmediateAction']}")
        
        print(f"\n💡 Explanation:")
        print(f"   Reason: {data['explanation']['reason']}")
        print(f"   Key Signals:")
        for signal in data['explanation']['signals']:
            print(f"      - {signal}")
        
        if data['explanation'].get('physicsAnalysis'):
            print(f"\n🔬 Physics Analysis:")
            for key, analysis in data['explanation']['physicsAnalysis'].items():
                print(f"   {key.upper()}: {analysis}")
        
        print(f"\n🔧 Recommended Action:")
        print(f"   {data['recommendedAction']}")
        
        print(f"\n⏱️  Processing Time: {data['processingTimeMs']:.2f}ms")
        
        # Assertions based on scenario
        if scenario == "critical":
            assert data['riskLevel'] in ['CRITICAL', 'HIGH']
            assert data['requiresImmediateAction'] == True
            assert data['severity'] > 0.7
        
        if scenario == "normal":
            assert data['riskLevel'] in ['LOW', 'MEDIUM']
            assert data['predictedFailureType'] == 'NORMAL'
        
        if scenario == "bearing_failure":
            assert data['predictedFailureType'] in ['BEARING_FAILURE', 'COMBINED_FAILURE']
        
        print(f"\n✅ {scenario.upper()} prediction test passed")
    else:
        print(f"❌ Error: {response.text}")
        raise AssertionError(f"Prediction failed with status {response.status_code}")


def test_batch_prediction():
    """Test batch prediction endpoint."""
    print_section("Testing Batch Prediction")
    
    telemetry_batch = [
        create_test_telemetry("normal"),
        create_test_telemetry("bearing_failure"),
        create_test_telemetry("critical")
    ]
    
    # Update machine IDs
    for i, telemetry in enumerate(telemetry_batch):
        telemetry['machineId'] = i + 1
    
    request_data = {"telemetry": telemetry_batch}
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=request_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        
        print(f"\n📊 Batch Results:")
        print(f"   Total Predictions: {len(data['predictions'])}")
        print(f"   Batch Processing Time: {data['batchProcessingTimeMs']:.2f}ms")
        print(f"   Avg Time per Prediction: {data['batchProcessingTimeMs'] / len(data['predictions']):.2f}ms")
        
        for i, prediction in enumerate(data['predictions']):
            print(f"\n   Machine {prediction['machineId']}:")
            print(f"      RUL: {prediction['predictedRUL']:.1f} cycles")
            print(f"      Risk: {prediction['riskLevel']}")
            print(f"      Failure Type: {prediction['predictedFailureType']}")
            print(f"      Immediate Action: {prediction['requiresImmediateAction']}")
        
        assert len(data['predictions']) == 3
        print(f"\n✅ Batch prediction test passed")
    else:
        print(f"❌ Error: {response.text}")
        raise AssertionError(f"Batch prediction failed with status {response.status_code}")


def test_anomaly_detection_sequence():
    """Test anomaly detection with temporal sequence."""
    print_section("Testing Anomaly Detection with Temporal Sequence")
    
    print("Sending sequence of telemetry to build history...")
    
    # Send normal readings first
    for i in range(5):
        telemetry = create_test_telemetry("normal")
        telemetry['machineId'] = 99  # Use dedicated machine ID
        telemetry['bearingWear'] = 0.2 + (i * 0.02)  # Gradual increase
        
        response = requests.post(f"{BASE_URL}/predict/single", json=telemetry)
        print(f"   Cycle {i+1}: RUL={response.json()['predictedRUL']:.1f}, "
              f"Anomaly={response.json()['anomalyProbability']:.2%}")
    
    # Send accelerated degradation
    print("\nSending accelerated degradation...")
    for i in range(3):
        telemetry = create_test_telemetry("accelerated_degradation")
        telemetry['machineId'] = 99
        telemetry['bearingWear'] = 0.3 + (i * 0.15)  # Rapid increase
        
        response = requests.post(f"{BASE_URL}/predict/single", json=telemetry)
        data = response.json()
        print(f"   Cycle {i+6}: RUL={data['predictedRUL']:.1f}, "
              f"Anomaly={data['anomalyProbability']:.2%}, "
              f"Type={data['anomalyType']}")
    
    # Last prediction should detect anomaly
    assert data['anomalyProbability'] > 0.3 or data['anomalyType'] != 'NONE'
    
    print(f"\n✅ Anomaly detection sequence test passed")


def run_all_tests():
    """Run all integration tests."""
    print("\n" + "="*60)
    print("  ENHANCED ML SERVICE INTEGRATION TESTS")
    print("="*60)
    
    try:
        # Basic endpoint tests
        test_health()
        test_model_info()
        test_capabilities()
        
        # Prediction tests for different scenarios
        test_single_prediction("normal")
        test_single_prediction("bearing_failure")
        test_single_prediction("thermal_failure")
        test_single_prediction("lubrication_failure")
        test_single_prediction("critical")
        test_single_prediction("accelerated_degradation")
        
        # Batch prediction test
        test_batch_prediction()
        
        # Temporal anomaly detection test
        test_anomaly_detection_sequence()
        
        print_section("ALL TESTS PASSED ✅")
        print("The enhanced ML service is working correctly!")
        print("All capabilities verified:")
        print("  ✅ RUL Prediction")
        print("  ✅ Anomaly Detection")
        print("  ✅ Failure Classification")
        print("  ✅ Risk Assessment")
        print("  ✅ Explainable AI")
        print("  ✅ Maintenance Recommendations")
        
    except Exception as e:
        print_section("TEST FAILED ❌")
        print(f"Error: {str(e)}")
        raise


if __name__ == "__main__":
    print("\n🚀 Starting Enhanced ML Service Integration Tests...")
    print("Make sure the service is running on http://localhost:8000")
    print("Start with: python app/main_v2.py\n")
    
    input("Press Enter to start tests...")
    
    run_all_tests()
