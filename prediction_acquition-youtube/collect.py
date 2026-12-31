import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests

# Adjust path to import local modules
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, "../"))

from data_processing import DataProcessing

# -*- coding: utf-8 -*-
import os
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
import google_auth_oauthlib.flow
import googleapiclient.discovery

# Use YouTube readonly scope
scopes = ["https://www.googleapis.com/auth/youtube.readonly"]

def main(script_dir):
    # Allow HTTP for local testing
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

    api_service_name = "youtube"
    api_version = "v3"
    
    # Expecting client_secret.json in the same folder as this script
    client_secrets_file = os.path.join(script_dir, "../hide/client_secret_898346601445-4dihq5nk3m18qsj58qk9uechkslevt0a.apps.googleusercontent.com.json")
    # client_secrets_file = "client_secret.json"
    token_file = "token.json"

    creds = None

    # 1. Try to load existing token
    if os.path.exists(token_file):
        print("Found existing token.json, loading credentials...")
        creds = Credentials.from_authorized_user_file(token_file, scopes)

    # 2. If token doesn't exist or is invalid, run the login flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            print("Token expired, refreshing...")
            creds.refresh(Request())
        else:
            print("No valid token found. Starting browser login flow...")
            flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
                client_secrets_file, scopes)
            
            # This opens your browser
            creds = flow.run_local_server(host='127.0.0.1', port=8080)
            
            # 3. Save the credentials so you don't have to log in next time
            with open(token_file, 'w') as token:
                token.write(creds.to_json())
                print("Successfully created and saved token.json!")

    # 4. Build the YouTube client and run the request
    youtube = googleapiclient.discovery.build(
        api_service_name, api_version, credentials=creds)

    request = youtube.channels().list(
        part="snippet,contentDetails,statistics",
        id="UC_x5XG1OV2P6uZZ5FSM9Ttw"
    )
    response = request.execute()
    print("\nAPI Response:")
    print(response)

if __name__ == "__main__":
    main(script_dir)
