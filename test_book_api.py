#!/usr/bin/env python3
"""
Test script for the Book Summary Generator FastAPI
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8001"

def test_health():
    """Test the health endpoint"""
    print("🔍 Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            print("✅ Health check passed!")
            print(f"Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")

def test_generate_summary():
    """Test the book summary generation"""
    print("\n📚 Testing book summary generation...")
    
    book_data = {
        "title": "The Very Hungry Caterpillar",
        "author": "Eric Carle"
    }
    
    try:
        print(f"Generating summary for: {book_data['title']} by {book_data['author']}")
        response = requests.post(
            f"{BASE_URL}/generate",
            json=book_data,
            timeout=300  # 5 minutes timeout
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Summary generated successfully!")
            print(f"Response: {json.dumps(result, indent=2)}")
            return result
        else:
            print(f"❌ Generation failed: {response.status_code}")
            print(f"Error: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Generation error: {e}")
        return None

def test_list_files():
    """Test the file listing endpoint"""
    print("\n📁 Testing file listing...")
    try:
        response = requests.get(f"{BASE_URL}/files")
        if response.status_code == 200:
            result = response.json()
            print("✅ Files listed successfully!")
            print(f"Total files: {result['total_files']}")
            for file_info in result['files'][:3]:  # Show first 3 files
                print(f"  - {file_info['filename']} ({file_info['size']} bytes)")
        else:
            print(f"❌ File listing failed: {response.status_code}")
    except Exception as e:
        print(f"❌ File listing error: {e}")

def main():
    """Run all tests"""
    print("🚀 Testing Book Summary Generator FastAPI")
    print("📋 Using hardcoded service account: vertex-express@soy-vision-468205-g5.iam.gserviceaccount.com")
    print("=" * 50)
    
    # Test health
    test_health()
    
    # Test summary generation
    result = test_generate_summary()
    
    # Test file listing
    test_list_files()
    
    print("\n🎉 Testing completed!")
    
    if result and result.get('success'):
        print("\n📋 Generated files:")
        data = result.get('data', {})
        if data.get('pdf_path'):
            print(f"  📄 PDF: {data['pdf_path']}")
        if data.get('audio_url'):
            print(f"  🎵 Audio: {data['audio_url']}")
        if data.get('json_path'):
            print(f"  📊 JSON: {data['json_path']}")

if __name__ == "__main__":
    main()
