"""
Groq Whisper STT Handler
Handles speech-to-text using Groq's Whisper API endpoint
"""

import os
import requests
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class GroqWhisperSTT:
    """
    Groq Whisper STT handler
    Endpoint: https://api.groq.com/openai/v1/audio/transcriptions
    Model: whisper-large-v3
    """
    
    def __init__(self):
        self.api_key = os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found")
        
        self.endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"
        self.model = "whisper-large-v3"
    
    def transcribe(
        self,
        audio_file_path: str,
        language: str = "en",
        prompt: Optional[str] = None
    ) -> dict:
        """
        Transcribe audio file using Groq Whisper
        
        Args:
            audio_file_path: Path to audio file (mp3, wav, webm, etc.)
            language: Language code (default: en)
            prompt: Optional context for better transcription
        
        Returns:
            dict with 'text' key containing transcription
        """
        
        try:
            with open(audio_file_path, 'rb') as audio_file:
                files = {
                    'file': (os.path.basename(audio_file_path), audio_file, 'audio/webm')
                }
                
                data = {
                    'model': self.model,
                    'language': language,
                    'response_format': 'json',
                    'temperature': 0.0  # Deterministic transcription
                }
                
                if prompt:
                    data['prompt'] = prompt
                
                headers = {
                    'Authorization': f'Bearer {self.api_key}'
                }
                
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=30
                )
                
                response.raise_for_status()
                result = response.json()
                
                return {
                    'text': result.get('text', ''),
                    'language': result.get('language', 'en'),
                    'duration': result.get('duration', 0)
                }
                
        except requests.exceptions.RequestException as e:
            print(f"Groq Whisper API error: {e}")
            return {
                'text': '',
                'error': str(e)
            }
        except Exception as e:
            print(f"Transcription error: {e}")
            return {
                'text': '',
                'error': str(e)
            }
    
    def transcribe_from_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "en"
    ) -> dict:
        """
        Transcribe audio from bytes
        
        Args:
            audio_bytes: Audio file bytes
            filename: Filename for the audio
            language: Language code
        
        Returns:
            dict with 'text' key
        """
        
        try:
            files = {
                'file': (filename, audio_bytes, 'audio/webm')
            }
            
            data = {
                'model': self.model,
                'language': language,
                'response_format': 'json',
                'temperature': 0.0
            }
            
            headers = {
                'Authorization': f'Bearer {self.api_key}'
            }
            
            response = requests.post(
                self.endpoint,
                headers=headers,
                files=files,
                data=data,
                timeout=30
            )
            
            response.raise_for_status()
            result = response.json()
            
            return {
                'text': result.get('text', ''),
                'language': result.get('language', 'en'),
                'duration': result.get('duration', 0)
            }
            
        except Exception as e:
            print(f"Transcription from bytes error: {e}")
            return {
                'text': '',
                'error': str(e)
            }
