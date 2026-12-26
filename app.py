import os, joblib, tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from train_model import train_and_save

MODEL="models/vehicle_price_model.joblib"
if not os.path.exists(MODEL): train_and_save()
model=joblib.load(MODEL)

root=tk.Tk(); root.title("Used Vehicle Resale Price Predictor"); root.geometry("560x500")
frame=ttk.Frame(root,padding=24); frame.pack(fill="both",expand=True)
ttk.Label(frame,text="Used Vehicle Resale Price Predictor",font=("Arial",18,"bold")).pack(pady=12)
ttk.Label(frame,text="Enter vehicle details to estimate its resale value.").pack(pady=5)
form=ttk.Frame(frame); form.pack(fill="x",pady=15)
brands=["Maruti Suzuki","Hyundai","Tata","Honda","Toyota","Mahindra","Kia","Renault"]
fuels=["Petrol","Diesel","CNG","Electric"]
brand=tk.StringVar(value="Hyundai"); fuel=tk.StringVar(value="Petrol")
mileage=tk.StringVar(value="45000"); year=tk.StringVar(value="2021")
fields=[
    ("Brand",ttk.Combobox(form,textvariable=brand,values=brands,state="readonly")),
    ("Mileage driven (km)",ttk.Entry(form,textvariable=mileage)),
    ("Fuel type",ttk.Combobox(form,textvariable=fuel,values=fuels,state="readonly")),
    ("Manufacturing year",ttk.Entry(form,textvariable=year))
]
for i,(label,widget) in enumerate(fields):
    ttk.Label(form,text=label).grid(row=i,column=0,sticky="w",pady=9)
    widget.grid(row=i,column=1,sticky="ew",pady=9)
form.columnconfigure(1,weight=1)
output=tk.StringVar(value="Your estimated price will appear here.")
ttk.Label(frame,textvariable=output,font=("Arial",15,"bold"),foreground="green",wraplength=470).pack(pady=18)

def predict():
    try:
        km=int(mileage.get()); yr=int(year.get())
        if km<0 or km>500000: raise ValueError("Mileage must be between 0 and 500,000 km.")
        if yr<1990 or yr>2026: raise ValueError("Enter a year from 1990 to 2026.")
        sample=pd.DataFrame([{"brand":brand.get(),"mileage_km":km,"fuel_type":fuel.get(),"manufacturing_year":yr}])
        value=float(model.predict(sample)[0])
        output.set("Estimated resale value: ₹{:,.0f}".format(value))
    except Exception as e: messagebox.showerror("Input error",str(e))

def retrain():
    global model
    try:
        train_and_save(); model=joblib.load(MODEL)
        messagebox.showinfo("Success","Model retrained using data/vehicles.csv")
    except Exception as e: messagebox.showerror("Training error",str(e))

ttk.Button(frame,text="Predict Resale Price",command=predict).pack(fill="x",ipady=7)
ttk.Button(frame,text="Retrain Model",command=retrain).pack(fill="x",pady=8)
ttk.Label(frame,text="Academic demo dataset is synthetic, not real market sales. Actual prices also depend on model, condition, ownership, location and service history.",wraplength=480).pack(pady=15)
root.mainloop()
