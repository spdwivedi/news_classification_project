import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import load_and_preprocess
from src.train import train_model
from src.evaluate import evaluate_model

# ==========================================
# MAIN EXECUTION FLOW
# ==========================================
def main():
    print("=======================================")
    print("   NEWS CLASSIFICATION PIPELINE STARTED")
    print("=======================================")
    
    try:
        load_and_preprocess()
        train_model()
        final_accuracy = evaluate_model()
        
        print("=======================================")
        print(f"   PIPELINE COMPLETED SUCCESSFULLY")
        print(f"   FINAL ACCURACY: {final_accuracy:.2%}")
        print("=======================================")
        
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()