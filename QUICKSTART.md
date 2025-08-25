Prerequisites:

    Python 3.9–3.11 recommended

    Git

    (Optional) Streamlit Cloud account
    
    OS Notes:
        macOS/Linux commands use python3 and source venv/bin/activate
        Windows uses python and venv\Scripts\activate

Clone Repo:

    git clone https://github.com/dcharles17/Real-Estate-Price-Estimator.git
    cd Real-Estate-Price-Estimator

Create Virtual Environment
    macOs / Linux
        python3 -m venv venv
        source venv/bin/activate
        pip install --upgrade pip
        pip install -r requirements.txt
    Windows (PowerShell)
        python -m venv venv
        venv\Scripts\activate
        python -m pip install --upgrade pip
        pip install -r requirements.txt


Train the Model:

    This will:
        Clean and encode data
        Train a RandomForestRegressor
        Save artifacts to models/
   
    Run: python train.py

    This will save artifacts in the models directory and prints metrics

Security(Optional but recommended):

    Set a password in Streamlit secrets (Cloud) or local .streamlit/secrets.toml

    Here is what the password should look like:
        APP_PASSWORD = "yourStrongPassword"
        
Run the App:
    
    Run: streamlit run app.py

    Your browser will open to the local app (URL shown in terminal, usually http://localhost:8501).

    If a password is set, enter it once; the login widgets will disappear after success.

    Try a prediction and watch logs/predictions.csv update automatically.



OPTIONAL: Deployment (Streamlit Cloud):

    Push repo to GitHub (main branch)
    In Streamlit Cloud: New app -> point to app.py -> set secrets -> deploy

Troubleshooting:
     
     1. "ModuleNotFoundError No module named 'sklearn' / 'loblib' /..."

        Re activate venv and install requirements
        Run: macOS: source venv/bin/activate    Windows: venv\Scripts\activate
            pip install -r requirements.tx
        
    2. "FileNotFoundError: modles/house_price_model.pkl not found"

        Run: python3 train.py

    3. "Number of features is X, expected Y"

        Ensure you’re using Kaggle-native inputs (GrLivArea, BedroomAbvGr, FullBath, Neighborhood) and the same encoder saved during training (encoder.pkl). The provided app already handles this; retrain if artifacts are stale.

        Run: python3 train.pu

    4. Streamlit page is blank after adding password

        Verify secrects.toml is valid TOML. Verify quotes are present:
        APP_PASSWORD = "password123456"
        Then restart the app, run: streamlit run app.py

    5. OneHotEncoder errors
        
        Run: pip install --upgrade scikit-learn