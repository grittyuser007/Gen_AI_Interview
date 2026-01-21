"""
Natural voice synthesis using Google Text-to-Speech
Provides more natural sounding voice than pyttsx3
"""

from gtts import gTTS
import os
import tempfile
import base64
from typing import Optional
import threading


class NaturalVoiceHandler:
    """
    Handle text-to-speech with natural-sounding voices using gTTS
    Returns audio as base64 for streaming to frontend
    """
    
    def __init__(self, language='en', accent='com'):
        """
        Initialize voice handler
        
        Args:
            language: Language code (default: 'en' for English)
            accent: TLD for accent (com=US, co.uk=UK, co.in=Indian, etc.)
        """
        self.language = language
        self.accent = accent
        self.temp_dir = tempfile.gettempdir()
    
    def text_to_speech_base64(self, text: str, slow: bool = False) -> Optional[str]:
        """
        Convert text to speech and return as base64 encoded audio
        
        Args:
            text: Text to convert to speech
            slow: Whether to speak slowly
            
        Returns:
            Base64 encoded MP3 audio or None if error
        """
        try:
            # Create TTS object
            tts = gTTS(text=text, lang=self.language, tld=self.accent, slow=slow)
            
            # Save to temporary file
            temp_file = os.path.join(self.temp_dir, f"tts_{os.getpid()}.mp3")
            tts.save(temp_file)
            
            # Read file and encode to base64
            with open(temp_file, 'rb') as audio_file:
                audio_data = audio_file.read()
                audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            
            # Clean up temp file
            try:
                os.remove(temp_file)
            except:
                pass
            
            return audio_base64
            
        except Exception as e:
            print(f"Error generating speech: {e}")
            return None
    
    def text_to_speech_file(self, text: str, output_path: str, slow: bool = False) -> bool:
        """
        Convert text to speech and save to file
        
        Args:
            text: Text to convert
            output_path: Path to save MP3 file
            slow: Whether to speak slowly
            
        Returns:
            True if successful, False otherwise
        """
        try:
            tts = gTTS(text=text, lang=self.language, tld=self.accent, slow=slow)
            tts.save(output_path)
            return True
        except Exception as e:
            print(f"Error saving speech to file: {e}")
            return False
    
    def get_audio_url(self, text: str) -> str:
        """
        Generate audio and return as data URL for HTML5 audio element
        
        Args:
            text: Text to convert to speech
            
        Returns:
            Data URL string
        """
        audio_base64 = self.text_to_speech_base64(text)
        if audio_base64:
            return f"data:audio/mp3;base64,{audio_base64}"
        return ""


class StreamingVoiceHandler:
    """
    Alternative voice handler that can work with streaming responses
    Useful for progressive text generation
    """
    
    def __init__(self):
        self.base_handler = NaturalVoiceHandler()
        self.audio_queue = []
        self.is_speaking = False
    
    def speak_text_async(self, text: str, callback=None):
        """
        Speak text asynchronously
        
        Args:
            text: Text to speak
            callback: Optional callback when speech completes
        """
        def _speak():
            self.is_speaking = True
            audio_base64 = self.base_handler.text_to_speech_base64(text)
            self.audio_queue.append(audio_base64)
            self.is_speaking = False
            if callback:
                callback(audio_base64)
        
        thread = threading.Thread(target=_speak)
        thread.daemon = True
        thread.start()
    
    def get_queued_audio(self) -> list:
        """Get all queued audio and clear the queue"""
        audio = self.audio_queue.copy()
        self.audio_queue.clear()
        return audio
    
    def clear_queue(self):
        """Clear the audio queue"""
        self.audio_queue.clear()


# For testing
if __name__ == "__main__":
    handler = NaturalVoiceHandler()
    
    test_text = "Hello! I'm your AI interviewer. Let's begin with a question about your experience with Python."
    
    print("Generating speech...")
    audio_base64 = handler.text_to_speech_base64(test_text)
    
    if audio_base64:
        print(f"Generated audio (first 100 chars): {audio_base64[:100]}...")
        print(f"Total length: {len(audio_base64)} characters")
    else:
        print("Failed to generate audio")
