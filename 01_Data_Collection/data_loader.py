import pandas as pd
import os
def load_sms_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError("Dataset file not found")
    df=df.read_csv(file_path,sep="\t",header=None,names=["label","message"],encoding="utf-8")
    return df
if __name__=="__main__":
    file_path="../datasets/raw/SMSSpamCollection"
    df=load_sms_data(file_path)
    print("Dataset loaded Successfully !")
    print("Shape:",df.shape)
    print(df.head())
        