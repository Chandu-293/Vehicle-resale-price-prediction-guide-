import os, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH="data/vehicles.csv"
MODEL_PATH="models/vehicle_price_model.joblib"

def train_and_save():
    data=pd.read_csv(DATA_PATH).dropna()
    features=["brand","mileage_km","fuel_type","manufacturing_year"]
    X=data[features]; y=data["resale_price_inr"]
    prep=ColumnTransformer([
        ("cat",OneHotEncoder(handle_unknown="ignore"),["brand","fuel_type"]),
        ("num","passthrough",["mileage_km","manufacturing_year"])
    ])
    pipe=Pipeline([("prep",prep),("model",RandomForestRegressor(
        n_estimators=250,random_state=42,min_samples_leaf=2))])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    pipe.fit(X_train,y_train); pred=pipe.predict(X_test)
    print("MAE: ₹{:,.0f}".format(mean_absolute_error(y_test,pred)))
    print("RMSE: ₹{:,.0f}".format(mean_squared_error(y_test,pred)**.5))
    print("R2: {:.3f}".format(r2_score(y_test,pred)))
    os.makedirs("models",exist_ok=True); joblib.dump(pipe,MODEL_PATH)
    print("Saved model:",MODEL_PATH)
    print("Metrics are based only on synthetic demo data.")
    return pipe

if __name__=="__main__": train_and_save()
