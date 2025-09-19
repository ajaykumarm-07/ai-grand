#!/usr/bin/env python3
"""
Test script for CNS Authentication & Role-Based Access Control

This script demonstrates and tests the authentication system functionality:
- Bootstrap admin key usage
- API key creation for different roles
- Permission testing across roles
- Error handling verification

Usage:
    python test_auth_system.py

Prerequisites:
    - CNS authentication service running on port 8020
    - Database initialized with bootstrap admin key
    - requests library: pip install requests
"""

import requests
import json
import time
import sys
from typing import Optional, Dict, Any

# Configuration
BASE_URL = "http://localhost:8020"
HEADERS = {"Content-Type": "application/json"}

class CNSAuthTester:
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.admin_key: Optional[str] = None
        self.editor_key: Optional[str] = None
        self.viewer_key: Optional[str] = None
        self.test_results = []

    def log_test(self, test_name: str, success: bool, details: str = ""):
        """Log test result"""
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if details:
            print(f"   {details}")
        
        self.test_results.append({
            "test": test_name,
            "success": success,
            "details": details
        })

    def make_request(self, method: str, endpoint: str, headers: Dict = None, data: Dict = None) -> requests.Response:
        """Make HTTP request with error handling"""
        url = f"{self.base_url}{endpoint}"
        request_headers = HEADERS.copy()
        if headers:
            request_headers.update(headers)
        
        try:
            if method.upper() == "GET":
                return requests.get(url, headers=request_headers)
            elif method.upper() == "POST":
                return requests.post(url, headers=request_headers, json=data)
            elif method.upper() == "PUT":
                return requests.put(url, headers=request_headers, json=data)
            elif method.upper() == "DELETE":
                return requests.delete(url, headers=request_headers)
        except requests.exceptions.RequestException as e:
            print(f"❌ Connection error: {e}")
            print(f"   Make sure the authentication service is running on {self.base_url}")
            sys.exit(1)

    def test_health_check(self):
        """Test public health endpoint"""
        print("\n🔍 Testing Health Check...")
        
        response = self.make_request("GET", "/health")
        
        if response.status_code == 200:
            data = response.json()
            self.log_test("Public health check", True, f"Service: {data.get('service')}")
        else:
            self.log_test("Public health check", False, f"Status: {response.status_code}")

    def get_bootstrap_admin_key(self) -> bool:
        """Get bootstrap admin key from user input"""
        print("\n🔑 Bootstrap Admin Key Setup")
        print("When you started the authentication service, it should have displayed:")
        print("🔑 Default admin API key created: cns_ABC123...")
        print("⚠️  Store this key securely - it won't be shown again!")
        print()
        
        key = input("Enter your bootstrap admin API key: ").strip()
        
        if not key.startswith("cns_"):
            print("❌ Invalid key format. API keys should start with 'cns_'")
            return False
        
        self.admin_key = key
        
        # Test the key
        response = self.make_request("GET", "/auth/me", headers={"X-API-Key": key})
        
        if response.status_code == 200:
            data = response.json()
            self.log_test("Bootstrap admin key validation", True, 
                         f"Role: {data.get('role')}, Name: {data.get('api_key_name')}")
            return True
        else:
            self.log_test("Bootstrap admin key validation", False, 
                         f"Status: {response.status_code}, Response: {response.text}")
            return False

    def test_user_info(self):
        """Test getting current user information"""
        print("\n🔍 Testing User Information...")
        
        if not self.admin_key:
            self.log_test("User info test", False, "No admin key available")
            return
        
        response = self.make_request("GET", "/auth/me", headers={"X-API-Key": self.admin_key})
        
        if response.status_code == 200:
            data = response.json()
            expected_perms = ["read", "write", "delete", "manage_users", "manage_api_keys"]
            has_all_perms = all(perm in data.get("permissions", []) for perm in expected_perms)
            
            self.log_test("Get user info", has_all_perms, 
                         f"Role: {data.get('role')}, Permissions: {len(data.get('permissions', []))}")
        else:
            self.log_test("Get user info", False, f"Status: {response.status_code}")

    def test_create_api_keys(self):
        """Test creating API keys for different roles"""
        print("\n🔍 Testing API Key Creation...")
        
        if not self.admin_key:
            self.log_test("API key creation test", False, "No admin key available")
            return
        
        # Create editor key
        editor_data = {
            "name": f"test-editor-{int(time.time())}",
            "role": "editor",
            "description": "Test editor key created by automation"
        }
        
        response = self.make_request("POST", "/auth/api-keys", 
                                   headers={"X-API-Key": self.admin_key}, 
                                   data=editor_data)
        
        if response.status_code == 200:
            data = response.json()
            self.editor_key = data.get("api_key")
            self.log_test("Create editor API key", True, 
                         f"Key ID: {data.get('key_info', {}).get('id')}")
        else:
            self.log_test("Create editor API key", False, f"Status: {response.status_code}")
        
        # Create viewer key
        viewer_data = {
            "name": f"test-viewer-{int(time.time())}",
            "role": "viewer",
            "description": "Test viewer key created by automation"
        }
        
        response = self.make_request("POST", "/auth/api-keys", 
                                   headers={"X-API-Key": self.admin_key}, 
                                   data=viewer_data)
        
        if response.status_code == 200:
            data = response.json()
            self.viewer_key = data.get("api_key")
            self.log_test("Create viewer API key", True, 
                         f"Key ID: {data.get('key_info', {}).get('id')}")
        else:
            self.log_test("Create viewer API key", False, f"Status: {response.status_code}")

    def test_list_api_keys(self):
        """Test listing API keys"""
        print("\n🔍 Testing API Key Listing...")
        
        if not self.admin_key:
            self.log_test("List API keys test", False, "No admin key available")
            return
        
        response = self.make_request("GET", "/auth/api-keys", 
                                   headers={"X-API-Key": self.admin_key})
        
        if response.status_code == 200:
            data = response.json()
            key_count = len(data)
            self.log_test("List API keys", True, f"Found {key_count} keys")
        else:
            self.log_test("List API keys", False, f"Status: {response.status_code}")

    def test_role_permissions(self):
        """Test role-based permission enforcement"""
        print("\n🔍 Testing Role-Based Permissions...")
        
        # Test admin permissions
        if self.admin_key:
            response = self.make_request("GET", "/protected/admin-only", 
                                       headers={"X-API-Key": self.admin_key})
            self.log_test("Admin access to admin endpoint", 
                         response.status_code == 200, 
                         f"Status: {response.status_code}")
        
        # Test editor permissions
        if self.editor_key:
            # Editor should access editor endpoint
            response = self.make_request("GET", "/protected/editor-or-admin", 
                                       headers={"X-API-Key": self.editor_key})
            self.log_test("Editor access to editor endpoint", 
                         response.status_code == 200, 
                         f"Status: {response.status_code}")
            
            # Editor should NOT access admin endpoint
            response = self.make_request("GET", "/protected/admin-only", 
                                       headers={"X-API-Key": self.editor_key})
            self.log_test("Editor denied admin endpoint", 
                         response.status_code == 403, 
                         f"Status: {response.status_code}")
        
        # Test viewer permissions
        if self.viewer_key:
            # Viewer should access any-auth endpoint
            response = self.make_request("GET", "/protected/any-authenticated", 
                                       headers={"X-API-Key": self.viewer_key})
            self.log_test("Viewer access to public endpoint", 
                         response.status_code == 200, 
                         f"Status: {response.status_code}")
            
            # Viewer should NOT access editor endpoint
            response = self.make_request("GET", "/protected/editor-or-admin", 
                                       headers={"X-API-Key": self.viewer_key})
            self.log_test("Viewer denied editor endpoint", 
                         response.status_code == 403, 
                         f"Status: {response.status_code}")

    def test_invalid_authentication(self):
        """Test invalid authentication scenarios"""
        print("\n🔍 Testing Invalid Authentication...")
        
        # Test missing API key
        response = self.make_request("GET", "/auth/me")
        self.log_test("Missing API key rejection", 
                     response.status_code == 401, 
                     f"Status: {response.status_code}")
        
        # Test invalid API key
        response = self.make_request("GET", "/auth/me", 
                                   headers={"X-API-Key": "cns_invalid_key_12345"})
        self.log_test("Invalid API key rejection", 
                     response.status_code == 401, 
                     f"Status: {response.status_code}")

    def test_system_stats(self):
        """Test system statistics endpoint"""
        print("\n🔍 Testing System Statistics...")
        
        if not self.admin_key:
            self.log_test("System stats test", False, "No admin key available")
            return
        
        response = self.make_request("GET", "/system/stats", 
                                   headers={"X-API-Key": self.admin_key})
        
        if response.status_code == 200:
            data = response.json()
            total_keys = data.get("total_api_keys", 0)
            active_keys = data.get("active_api_keys", 0)
            self.log_test("Get system statistics", True, 
                         f"Total: {total_keys}, Active: {active_keys}")
        else:
            self.log_test("Get system statistics", False, f"Status: {response.status_code}")

    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*60)
        print("🧪 TEST SUMMARY")
        print("="*60)
        
        passed = sum(1 for r in self.test_results if r["success"])
        total = len(self.test_results)
        
        print(f"Tests passed: {passed}/{total}")
        print(f"Success rate: {(passed/total)*100:.1f}%")
        
        if passed == total:
            print("\n🎉 All tests passed! Authentication system is working correctly.")
        else:
            print(f"\n⚠️  {total - passed} test(s) failed. Check the details above.")
            print("\nFailed tests:")
            for result in self.test_results:
                if not result["success"]:
                    print(f"  • {result['test']}: {result['details']}")

    def cleanup(self):
        """Clean up test data"""
        print("\n🧹 Cleaning up test data...")
        
        if not self.admin_key:
            return
        
        # List all keys and find test keys to delete
        response = self.make_request("GET", "/auth/api-keys", 
                                   headers={"X-API-Key": self.admin_key})
        
        if response.status_code == 200:
            keys = response.json()
            test_keys = [k for k in keys if k["name"].startswith("test-")]
            
            for key in test_keys:
                response = self.make_request("DELETE", f"/auth/api-keys/{key['id']}", 
                                           headers={"X-API-Key": self.admin_key})
                if response.status_code == 200:
                    print(f"   Deleted test key: {key['name']}")

    def run_all_tests(self):
        """Run complete test suite"""
        print("🚀 Starting CNS Authentication System Tests")
        print("="*60)
        
        # Core tests
        self.test_health_check()
        
        if not self.get_bootstrap_admin_key():
            print("\n❌ Cannot proceed without valid admin key")
            return
        
        self.test_user_info()
        self.test_create_api_keys()
        self.test_list_api_keys()
        self.test_role_permissions()
        self.test_invalid_authentication()
        self.test_system_stats()
        
        # Print results
        self.print_summary()
        
        # Cleanup
        cleanup_choice = input("\nClean up test API keys? (y/N): ").strip().lower()
        if cleanup_choice == 'y':
            self.cleanup()

def main():
    """Main test runner"""
    print("CNS Authentication System Test Suite")
    print("This script will test the authentication and role-based access control system.")
    print()
    
    # Check if service is running
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            print(f"❌ Authentication service not responding correctly at {BASE_URL}")
            sys.exit(1)
    except requests.exceptions.RequestException:
        print(f"❌ Cannot connect to authentication service at {BASE_URL}")
        print("   Make sure the service is running: uvicorn cns_auth_roles:app --port 8020")
        sys.exit(1)
    
    # Run tests
    tester = CNSAuthTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()