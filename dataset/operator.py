import pandas as pd
import numpy as np
import sxtwl
import lunarcalendar

from datetime import datetime
from lunarcalendar.converter import Solar, Converter


def extract_solar_components(date_str):
    dt = datetime.strptime(date_str, "%y-%m-%d %H:%M:%S")
    return pd.Series([dt.year - 2000, dt.month, dt.day, dt.hour, dt.minute])

def solar_to_lunar(date_str):
    date_str = date_str.split(' ')[0]
    solar_date = datetime.strptime(date_str, "%y-%m-%d")
    solar = Solar(solar_date.year, solar_date.month, solar_date.day)
    lunar = Converter.Solar2Lunar(solar)
    return pd.Series([lunar.year - 2000, lunar.month, lunar.day])

LOF_datapath = 'dataset/LOF.csv'
dataset = pd.read_csv(LOF_datapath, encoding='UTF-8')

feature = [' ', ' ',
           'date',
           'Skin_temperature','Surface_pressure','Surface_sensible_heat_flux','Total_cloud_cover',
           'Surface_net_solar_radiation','Total_precipitation_4h_ahead','10_metre_wind','Relative_humidity',
           'is_special_workday','is_special_holiday','is_holiday','is_workday','day_of_week','pricing','load']

dataset.columns = feature

dataset[['solar_year', 'solar_month', 'solar_day', 'month', 'minute']] = dataset['date'].apply(extract_solar_components)
dataset[['lunar_year', 'lunar_month', 'lunar_day']] = dataset['date'].apply(solar_to_lunar)

new_feature = ['lunar_year', 'lunar_month', 'lunar_day',
               'solar_year', 'solar_month', 'solar_day', 'month', 'minute',
               'Skin_temperature','Surface_pressure','Surface_sensible_heat_flux','Total_cloud_cover',
               'Surface_net_solar_radiation','Total_precipitation_4h_ahead','10_metre_wind','Relative_humidity',
               'is_special_workday','is_special_holiday','is_holiday','is_workday','day_of_week','pricing','load']

new_dataset = dataset[new_feature]

new_dataset.iloc[      : 106336].to_csv('dataset/LOF/Province.csv', encoding='UTF-8', index=False)
new_dataset.iloc[106336: 212672].to_csv('dataset/LOF/QD.csv', encoding='UTF-8', index=False)
new_dataset.iloc[212672: 323424].to_csv('dataset/LOF/DZ.csv', encoding='UTF-8', index=False)
new_dataset.iloc[323424:       ].to_csv('dataset/LOF/ZB.csv', encoding='UTF-8', index=False)

