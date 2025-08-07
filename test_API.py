#!/usr/bin/env python3
"""
Simple test script to verify Azure OpenAI API connection
Run this first before your main pipeline to debug API issues
"""

import os
from openai import AzureOpenAI

# Set your environment variables - use your actual key
# Configuration with CORRECT deployment name
endpoint = "https://azure-api-zixin.openai.azure.com/"
api_version = "2024-12-01-preview"
deployment = "gpt-4.1"  # ✅ FIXED: Changed from "gpt-4o" to "gpt-4.1"

def test_azure_openai():
    print("🧪 Testing Azure OpenAI API Connection...")
    print(f"📍 Endpoint: {endpoint}")
    print(f"📅 API Version: {api_version}")
    print(f"🚀 Deployment: {deployment}")
    print(f"🔑 API Key: {'SET' if os.environ.get('AZURE_OPENAI_API_KEY') else 'NOT SET'}")
    
    try:
        # Initialize client
        client = AzureOpenAI(
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=os.environ["AZURE_OPENAI_API_KEY"]
        )
        print("✅ Client initialized successfully")
        
        # Test with correct deployment name
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello! Please respond with 'API connection successful' if you can see this."}
            ],
            model=deployment,  # Now using "gpt-4.1"
            max_completion_tokens=100,
            temperature=0.3,
            top_p=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0
        )
        
        result = response.choices[0].message.content
        print(f"✅ SUCCESS! Response: {result}")
        print(f"📊 Usage: {response.usage}")
        return True
        
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        
        # Common error troubleshooting
        error_str = str(e).lower()
        if "not found" in error_str:
            print("\n🔍 Troubleshooting: 'Not Found' error")
            print("- The deployment name might be incorrect")
            print("- Check Azure OpenAI Studio for exact deployment name")
        elif "unauthorized" in error_str or "authentication" in error_str:
            print("\n🔍 Troubleshooting: Authentication error")
            print("- Verify your API key is correct")
            print("- Check if the key has expired")
        elif "quota" in error_str or "rate limit" in error_str:
            print("\n🔍 Troubleshooting: Rate limit or quota exceeded")
            print("- Check your Azure OpenAI usage quotas")
            print("- Wait a few minutes and try again")
        
        return False

def test_minimal():
    """Minimal test to confirm connection"""
    print("\n📝 Running minimal connection test...")
    
    try:
        client = AzureOpenAI(
            api_version="2024-12-01-preview",
            azure_endpoint="https://azure-api-zixin.openai.azure.com/",
            api_key=os.environ["AZURE_OPENAI_API_KEY"]
        )
        
        response = client.chat.completions.create(
            model="gpt-4.1",  # Using correct deployment name
            messages=[{"role": "user", "content": "Say 'hello'"}],
            max_completion_tokens=10
        )
        
        print(f"✅ Minimal test passed! Response: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"❌ Minimal test failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Azure OpenAI API Connection Test")
    print("=" * 60)
    
    # Run main test
    success = test_azure_openai()
    
    if not success:
        # Try minimal test as fallback
        test_minimal()
    else:
        print("\n🎉 All tests passed! Your Azure OpenAI connection is working.")
    
    print("\n" + "=" * 60)