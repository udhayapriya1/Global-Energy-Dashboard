# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

import pandas as pd
import json

app = FastAPI()

# Configure CORS properly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins in development
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)
#app.mount("/static", StaticFiles(directory="static"), name="static")

# Load data on startup
df = pd.read_csv('../data/owid-energy-data.csv')
df = df[df['year'] >= 2010].fillna(0)

# Comprehensive country to continent mapping
continent_map = {
    # North America
    'United States': 'North America', 'Canada': 'North America', 'Mexico': 'North America',
    'Guatemala': 'North America', 'Cuba': 'North America', 'Haiti': 'North America',
    'Dominican Republic': 'North America', 'Honduras': 'North America', 'Nicaragua': 'North America',
    'El Salvador': 'North America', 'Costa Rica': 'North America', 'Panama': 'North America',
    'Jamaica': 'North America', 'Trinidad and Tobago': 'North America', 'Bahamas': 'North America',
    'Belize': 'North America', 'Barbados': 'North America', 'Puerto Rico': 'North America',
    'Curacao': 'North America', 'Netherlands Antilles': 'North America',
    
    # South America
    'Brazil': 'South America', 'Argentina': 'South America', 'Colombia': 'South America',
    'Peru': 'South America', 'Venezuela': 'South America', 'Chile': 'South America',
    'Ecuador': 'South America', 'Bolivia': 'South America', 'Paraguay': 'South America',
    'Uruguay': 'South America', 'Guyana': 'South America', 'Suriname': 'South America',
    'French Guiana': 'South America',
    
    # Asia
    'China': 'Asia', 'India': 'Asia', 'Indonesia': 'Asia', 'Pakistan': 'Asia',
    'Bangladesh': 'Asia', 'Japan': 'Asia', 'Philippines': 'Asia', 'Vietnam': 'Asia',
    'Turkey': 'Asia', 'Iran': 'Asia', 'Thailand': 'Asia', 'Myanmar': 'Asia',
    'South Korea': 'Asia', 'Iraq': 'Asia', 'Afghanistan': 'Asia', 'Saudi Arabia': 'Asia',
    'Uzbekistan': 'Asia', 'Malaysia': 'Asia', 'Nepal': 'Asia', 'Yemen': 'Asia',
    'North Korea': 'Asia', 'Sri Lanka': 'Asia', 'Cambodia': 'Asia', 'Jordan': 'Asia',
    'Azerbaijan': 'Asia', 'United Arab Emirates': 'Asia', 'Tajikistan': 'Asia',
    'Israel': 'Asia', 'Hong Kong': 'Asia', 'Laos': 'Asia', 'Lebanon': 'Asia',
    'Singapore': 'Asia', 'Oman': 'Asia', 'Kuwait': 'Asia', 'Georgia': 'Asia',
    'Mongolia': 'Asia', 'Armenia': 'Asia', 'Qatar': 'Asia', 'Bahrain': 'Asia',
    'East Timor': 'Asia', 'Cyprus': 'Asia', 'Bhutan': 'Asia', 'Macao': 'Asia',
    'Brunei': 'Asia', 'Maldives': 'Asia', 'Kazakhstan': 'Asia', 'Kyrgyzstan': 'Asia',
    'Turkmenistan': 'Asia', 'Syria': 'Asia', 'Palestine': 'Asia', 'Taiwan': 'Asia',
    
    # Europe  
    'Russia': 'Europe', 'Germany': 'Europe', 'United Kingdom': 'Europe', 'France': 'Europe',
    'Italy': 'Europe', 'Spain': 'Europe', 'Ukraine': 'Europe', 'Poland': 'Europe',
    'Romania': 'Europe', 'Netherlands': 'Europe', 'Belgium': 'Europe', 'Czech Republic': 'Europe',
    'Greece': 'Europe', 'Portugal': 'Europe', 'Sweden': 'Europe', 'Hungary': 'Europe',
    'Belarus': 'Europe', 'Austria': 'Europe', 'Serbia': 'Europe', 'Switzerland': 'Europe',
    'Bulgaria': 'Europe', 'Denmark': 'Europe', 'Finland': 'Europe', 'Slovakia': 'Europe',
    'Norway': 'Europe', 'Ireland': 'Europe', 'Croatia': 'Europe', 'Bosnia and Herzegovina': 'Europe',
    'Albania': 'Europe', 'Lithuania': 'Europe', 'Slovenia': 'Europe', 'Latvia': 'Europe',
    'Estonia': 'Europe', 'North Macedonia': 'Europe', 'Moldova': 'Europe', 'Luxembourg': 'Europe',
    'Malta': 'Europe', 'Iceland': 'Europe', 'Montenegro': 'Europe', 'Czechia': 'Europe',
    'Kosovo': 'Europe', 'Andorra': 'Europe', 'Monaco': 'Europe', 'Liechtenstein': 'Europe',
    'San Marino': 'Europe', 'Vatican': 'Europe',
    
    # Africa
    'Nigeria': 'Africa', 'Ethiopia': 'Africa', 'Egypt': 'Africa', 'Democratic Republic of Congo': 'Africa',
    'South Africa': 'Africa', 'Tanzania': 'Africa', 'Kenya': 'Africa', 'Uganda': 'Africa',
    'Algeria': 'Africa', 'Sudan': 'Africa', 'Morocco': 'Africa', 'Angola': 'Africa',
    'Ghana': 'Africa', 'Mozambique': 'Africa', 'Madagascar': 'Africa', 'Cameroon': 'Africa',
    'Ivory Coast': 'Africa', 'Niger': 'Africa', 'Burkina Faso': 'Africa', 'Mali': 'Africa',
    'Malawi': 'Africa', 'Zambia': 'Africa', 'Senegal': 'Africa', 'Somalia': 'Africa',
    'Chad': 'Africa', 'Zimbabwe': 'Africa', 'Guinea': 'Africa', 'Rwanda': 'Africa',
    'Benin': 'Africa', 'Tunisia': 'Africa', 'Burundi': 'Africa', 'South Sudan': 'Africa',
    'Togo': 'Africa', 'Sierra Leone': 'Africa', 'Libya': 'Africa', 'Liberia': 'Africa',
    'Mauritania': 'Africa', 'Eritrea': 'Africa', 'Gambia': 'Africa', 'Botswana': 'Africa',
    'Namibia': 'Africa', 'Gabon': 'Africa', 'Lesotho': 'Africa', 'Guinea-Bissau': 'Africa',
    'Equatorial Guinea': 'Africa', 'Mauritius': 'Africa', 'Eswatini': 'Africa', 'Djibouti': 'Africa',
    'Comoros': 'Africa', 'Cape Verde': 'Africa', 'Sao Tome and Principe': 'Africa', 'Seychelles': 'Africa',
    'Central African Republic': 'Africa', 'Republic of Congo': 'Africa', 'Congo': 'Africa',
    
    # Oceania
    'Australia': 'Oceania', 'Papua New Guinea': 'Oceania', 'New Zealand': 'Oceania',
    'Fiji': 'Oceania', 'Solomon Islands': 'Oceania', 'Vanuatu': 'Oceania', 'Samoa': 'Oceania',
    'Kiribati': 'Oceania', 'Micronesia': 'Oceania', 'Tonga': 'Oceania', 'Palau': 'Oceania',
    'Marshall Islands': 'Oceania', 'Tuvalu': 'Oceania', 'Nauru': 'Oceania',
    'New Caledonia': 'Oceania',
    
    # Special regions and aggregates (mapping to most relevant continent)
    'World': 'World', 'Asia Pacific': 'Asia', 'EU-27': 'Europe', 'Europe (other)': 'Europe',
    'North America (other)': 'North America', 'South America (other)': 'South America',
    'Africa (other)': 'Africa', 'Asia (other)': 'Asia', 'Oceania (other)': 'Oceania',
    'OECD': 'World', 'Non-OECD': 'World', 'High-income countries': 'World',
    'Upper-middle-income countries': 'World', 'Lower-middle-income countries': 'World',
    'Low-income countries': 'World'
}
# First apply the explicit mapping
df['continent'] = df['country'].map(continent_map)

# Then clean up regional variations and aggregates
def clean_continent(row):
    if pd.notna(row['continent']):
        return row['continent']
    
    country = row['country']
    
    # Check for continental/regional keywords in the country name
    if 'Africa' in country or 'African' in country:
        return 'Africa'
    elif 'Asia' in country or 'Asian' in country or 'ASEAN' in country or 'CIS' in country or 'Middle East' in country:
        return 'Asia'
    elif 'Europe' in country or 'European' in country or 'EU' in country:
        return 'Europe'
    elif 'America' in country and ('North' in country or 'Central' in country or 'Caribbean' in country):
        return 'North America'
    elif 'America' in country and ('South' in country or 'Latin' in country):
        return 'South America'
    elif 'Oceania' in country or 'Pacific' in country:
        return 'Oceania'
    # Exclude aggregates and organizations
    elif country in ['World', 'OECD', 'Non-OECD', 'OPEC', 'Non-OPEC', 'G7', 'G20'] or 'income countries' in country:
        return None
    else:
        return 'Other'

df['continent'] = df.apply(clean_continent, axis=1)

# Filter out rows that are not valid continents
valid_continents = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']
df = df[df['continent'].isin(valid_continents)]


@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI!"}

@app.get("/api/energy/trends")
async def get_energy_trends():
    trends = df.groupby('year').agg({
        'renewables_consumption': 'sum',
        'fossil_fuel_consumption': 'sum'
    }).to_dict('index')
    return trends

@app.get("/api/energy/by-continent")
async def get_by_continent():
    latest_year = df['year'].max()
    continent_data = df[df['year'] == latest_year].groupby('continent').agg({
        'renewables_consumption': 'sum',
        'fossil_fuel_consumption': 'sum'
    }).to_dict('index')
    return continent_data

@app.get("/api/energy/top-countries")
async def get_top_countries():
    latest_year = df['year'].max()
    top_countries = df[df['year'] == latest_year].nlargest(10, 'primary_energy_consumption')[
        ['country', 'primary_energy_consumption', 'renewables_consumption']
    ].to_dict('records')
    return top_countries

app.mount("/static", StaticFiles(directory="../frontend", html=True), name="static")
