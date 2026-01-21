import pyttsx3
import threading
from typing import Callable, Optional

class VoiceHandler:
    """
    Handle text-to-speech (TTS) functionality for the interviewer.
    Note: Speech-to-text will be handled in the frontend using Web Speech API
    for better browser integration.
    """
    
    def __init__(self):
        """Initialize the TTS engine."""
        self.engine = None
        self.is_speaking = False
        self._init_engine()
    
    def _init_engine(self):
        """Initialize pyttsx3 engine with error handling."""
        try:
            self.engine = pyttsx3.init()
            
            # Configure voice properties
            self.engine.setProperty('rate', 150)  # Speed of speech
            self.engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)
            
            # Try to set a good voice (prefer female voice for interviewer)
            voices = self.engine.getProperty('voices')
            if len(voices) > 1:
                self.engine.setProperty('voice', voices[1].id)  # Usually female voice
            
        except Exception as e:
            print(f"Warning: Could not initialize TTS engine: {e}")
            self.engine = None
    
    def speak(self, text: str, callback: Optional[Callable] = None):
        """
        Convert text to speech.
        
        Args:
            text: The text to speak
            callback: Optional callback function to call when speech is done
        """
        if not self.engine:
            print(f"TTS not available. Would speak: {text}")
            if callback:
                callback()
            return
        
        def _speak():
            try:
                self.is_speaking = True
                self.engine.say(text)
                self.engine.runAndWait()
                self.is_speaking = False
                if callback:
                    callback()
            except Exception as e:
                print(f"Error during speech: {e}")
                self.is_speaking = False
                if callback:
                    callback()
        
        # Run in a separate thread to avoid blocking
        thread = threading.Thread(target=_speak)
        thread.daemon = True
        thread.start()
    
    def speak_blocking(self, text: str):
        """
        Convert text to speech (blocking version).
        
        Args:
            text: The text to speak
        """
        if not self.engine:
            print(f"TTS not available. Would speak: {text}")
            return
        
        try:
            self.is_speaking = True
            self.engine.say(text)
            self.engine.runAndWait()
            self.is_speaking = False
        except Exception as e:
            print(f"Error during speech: {e}")
            self.is_speaking = False
    
    def stop(self):
        """Stop current speech."""
        if self.engine and self.is_speaking:
            try:
                self.engine.stop()
                self.is_speaking = False
            except Exception as e:
                print(f"Error stopping speech: {e}")
    
    def is_busy(self) -> bool:
        """Check if currently speaking."""
        return self.is_speaking
    
    def cleanup(self):
        """Cleanup resources."""
        if self.engine:
            try:
                self.engine.stop()
            except:
                pass


# For testing
if __name__ == "__main__":
    handler = VoiceHandler()
    handler.speak_blocking("Hello! I am your AI interviewer. Let's begin the interview.")
    print("Speech completed!")
