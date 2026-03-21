import sys
from pathlib import Path
import numpy as np

# Setup path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from mental_state_engine.src.main import run_pipeline

def test_pipeline():
    print("Testing run_pipeline...")
    
    module_averages = {
        "mood": 4.0,
        "anxiety": 4.0,
        "social": 3.0,
        "sleep": 4.0,
        "energy": 2.0,
        "cognitive": 3.0
    }
    free_text = "I have been feeling very down lately and my sleep is terrible."
    latencies = [2.5, 3.1, 4.0, 2.2]
    affect_features = [0.2, 0.5, 0.8] + [0.0]*13 # 16-dim vector
    
    try:
        output = run_pipeline(module_averages, free_text, latencies, affect_features)
        print("Pipeline Output:", output)
        assert "risk_score" in output
        assert "risk_level" in output
        assert "consistency" in output
        print("Test Passed! ✓")
    except Exception as e:
        print("Test Failed! ✗")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
