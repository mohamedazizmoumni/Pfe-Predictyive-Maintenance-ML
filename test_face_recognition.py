#!/usr/bin/env python
"""
test_face_recognition.py

Quick test script to verify face recognition endpoints are working.
Requires: test images in the same directory or specified paths.

Usage:
    python test_face_recognition.py [path_to_test_image]

Example:
    python test_face_recognition.py /path/to/face.jpg
"""

import requests
import sys
import os
import json
from pathlib import Path

# Configuration
ML_SERVICE_BASE_URL = "http://localhost:8000"
FACE_ENROLL_URL = f"{ML_SERVICE_BASE_URL}/face/enroll"
FACE_RECOGNIZE_URL = f"{ML_SERVICE_BASE_URL}/face/recognize"
FACE_STATS_URL = f"{ML_SERVICE_BASE_URL}/face/stats"

# Colors for output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'


def test_service_health():
    """Test if ML service is running."""
    print(f"\n{YELLOW}1. Testing ML Service Health...{RESET}")
    try:
        response = requests.get(f"{ML_SERVICE_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print(f"{GREEN}✓ ML Service is running{RESET}")
            return True
        else:
            print(f"{RED}✗ ML Service returned status {response.status_code}{RESET}")
            return False
    except Exception as e:
        print(f"{RED}✗ Cannot reach ML Service at {ML_SERVICE_BASE_URL}{RESET}")
        print(f"  Error: {e}")
        return False


def test_face_enroll(image_path, user_id=1):
    """Test face enrollment endpoint."""
    print(f"\n{YELLOW}2. Testing Face Enrollment...{RESET}")
    
    if not os.path.exists(image_path):
        print(f"{RED}✗ Image file not found: {image_path}{RESET}")
        return False
    
    try:
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(
                f"{FACE_ENROLL_URL}?user_id={user_id}",
                files=files,
                timeout=10
            )
        
        if response.status_code == 200:
            result = response.json()
            print(f"{GREEN}✓ Face enrollment successful{RESET}")
            print(f"  Status: {result.get('status')}")
            print(f"  User ID: {result.get('user_id')}")
            print(f"  Encoding Count: {result.get('encoding_count')}")
            return True
        elif response.status_code == 400:
            print(f"{RED}✗ Face enrollment failed (400): {response.json().get('detail')}{RESET}")
            return False
        else:
            print(f"{RED}✗ Face enrollment failed with status {response.status_code}{RESET}")
            print(f"  Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"{RED}✗ Face enrollment error: {e}{RESET}")
        return False


def test_face_recognize(image_path):
    """Test face recognition endpoint."""
    print(f"\n{YELLOW}3. Testing Face Recognition...{RESET}")
    
    if not os.path.exists(image_path):
        print(f"{RED}✗ Image file not found: {image_path}{RESET}")
        return False
    
    try:
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(
                FACE_RECOGNIZE_URL,
                files=files,
                timeout=10
            )
        
        if response.status_code == 200:
            result = response.json()
            print(f"{GREEN}✓ Face recognition successful{RESET}")
            print(f"  User ID: {result.get('user_id')}")
            print(f"  Confidence: {result.get('confidence')}%")
            return True
        elif response.status_code == 401:
            print(f"{YELLOW}⚠ No matching face found (401){RESET}")
            print(f"  Detail: {response.json().get('detail')}")
            return False
        elif response.status_code == 400:
            print(f"{RED}✗ Face recognition failed (400): {response.json().get('detail')}{RESET}")
            return False
        else:
            print(f"{RED}✗ Face recognition failed with status {response.status_code}{RESET}")
            print(f"  Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"{RED}✗ Face recognition error: {e}{RESET}")
        return False


def test_face_stats():
    """Test face stats endpoint."""
    print(f"\n{YELLOW}4. Testing Face Stats...{RESET}")
    
    try:
        response = requests.get(FACE_STATS_URL, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            print(f"{GREEN}✓ Face stats retrieved{RESET}")
            print(f"  Total Users: {result.get('total_users')}")
            print(f"  Total Encodings: {result.get('total_encodings')}")
            print(f"  Avg per User: {result.get('average_encodings_per_user'):.2f}")
            return True
        else:
            print(f"{RED}✗ Face stats failed with status {response.status_code}{RESET}")
            return False
            
    except Exception as e:
        print(f"{RED}✗ Face stats error: {e}{RESET}")
        return False


def test_model_info():
    """Test model info endpoint."""
    print(f"\n{YELLOW}5. Testing Model Info...{RESET}")
    
    try:
        response = requests.get(f"{ML_SERVICE_BASE_URL}/model-info", timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            print(f"{GREEN}✓ Model info retrieved{RESET}")
            print(f"  Version: {result.get('version')}")
            print(f"  Model Loaded: {result.get('model_loaded')}")
            print(f"  Feature Count: {result.get('feature_count')}")
            return True
        else:
            print(f"{RED}✗ Model info failed{RESET}")
            return False
            
    except Exception as e:
        print(f"{RED}✗ Model info error: {e}{RESET}")
        return False


def main():
    """Run all tests."""
    print(f"\n{'='*60}")
    print(f"{'Face Recognition Service Test Suite':^60}")
    print(f"{'='*60}")
    
    # Get test image
    test_image = None
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        # Try to find a test image in current directory
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            images = list(Path('.').glob(ext))
            if images:
                test_image = str(images[0])
                print(f"\n{YELLOW}Using test image: {test_image}{RESET}")
                break
    
    # Run tests
    results = {
        "Service Health": test_service_health(),
        "Model Info": test_model_info(),
        "Face Stats": test_face_stats(),
    }
    
    # Only run face tests if we have an image
    if test_image:
        results["Face Enrollment"] = test_face_enroll(test_image, user_id=1)
        results["Face Recognition"] = test_face_recognize(test_image)
    else:
        print(f"\n{YELLOW}Skipping face tests (no test image provided){RESET}")
        print(f"  Usage: python test_face_recognition.py /path/to/test_image.jpg")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"{'Test Summary':^60}")
    print(f"{'='*60}")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = f"{GREEN}✓ PASS{RESET}" if result else f"{RED}✗ FAIL{RESET}"
        print(f"{test_name:.<45} {status}")
    
    print(f"{'='*60}")
    print(f"{YELLOW}Results: {passed}/{total} tests passed{RESET}")
    print(f"{'='*60}\n")
    
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
