import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso


# Učitavanje podataka iz CSV fajla
data = pd.read_csv(r"C:\Users\Vuk\Desktop\NANS\train.csv")

#print(data.head())

# Provera nedostajućih vrednosti
#print(data.isnull().sum())

#print(data.describe())

# Uklanjanje redova sa nedostajućim vrednostima
data = data.dropna(how='any', axis=0)

# Uklanjanje nerealnih vrednosti
data = data[(data['fare_amount'] >= 2) & (data['fare_amount'] <= 200)]
data = data[(data['passenger_count'] > 0) & (data['passenger_count'] <= 6)] # is data.describe vidimo da je svakako maksimalan broj putnika 6 ali zbog minimalne vrednosti 0 se stavlja ovaj uslov

# New York se nalazi otprilike između ovih koordinata
data = data[(data['pickup_longitude'] >= -75) & (data['pickup_longitude'] <= -72)]
data = data[(data['dropoff_longitude'] >= -75) & (data['dropoff_longitude'] <= -72)]
data = data[(data['pickup_latitude'] >= 40) & (data['pickup_latitude'] <= 42)]
data = data[(data['dropoff_latitude'] >= 40) & (data['dropoff_latitude'] <= 42)]

# Konvertovanje kolone 'pickup_datetime' u datetime format
data['pickup_datetime'] = pd.to_datetime(data['pickup_datetime'], errors='coerce')
data = data.dropna(subset=['pickup_datetime'])

# Uzimamo vreme u obliku sata iz datuma i dana u nedelji
data['hour'] = data['pickup_datetime'].dt.hour
data['day_of_week'] = data['pickup_datetime'].dt.dayofweek

# Funkcija za izračunavanje Haversine distance ( udaljenosti izmedju dve tacke na sferi)
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Radius Zemlje u kilometrima
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    distance = R * c
    return distance

data['distance'] = haversine_distance(
    data['pickup_latitude'], data['pickup_longitude'],
    data['dropoff_latitude'], data['dropoff_longitude']
)

# Filtriranje redova sa nerealnim vrednostima distance
data = data[(data['distance'] > 0) & (data['distance'] <= 100)]

# Prikaz konacnog skupa podataka nakon ciscenja
#print(data.head())
#print(data.describe())
#print(data.columns)

# Pocinjemo pripremu podataka za modelovanje
X = data[['distance', 'passenger_count', 'hour', 'day_of_week']]
y = data['fare_amount']

# Podela podataka na trening i test skup (koristimo funkciju iz sklearn i delimo podatke u odnosu 80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#print("Trening skup:", X_train.shape) #Broj redova i kolona
#print("Test skup:", X_test.shape)

# Kreiranje i treniranje modela linearne regresije
model = LinearRegression()
model.fit(X_train, y_train)

#print("Koeficijenti modela:", model.coef_)
#print("Intercept modela:", model.intercept_)

y_pred = model.predict(X_test)

r2= r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
sse = np.sum((y_test - y_pred) ** 2)
#print("R^2 (koeficijent determinacije):", r2)
#print("RMSE (koren srednje kvadratne greške):", rmse)
#print("SSE (suma kvadrata grešaka):", sse)

# Sada znamo da nas model objasnjava oko 60% varijacije u ceni voznje sto je okej 
# Upotrebom statsmodela cemo videti znacajnost svakog atributa i moci da poboljsamo model

X_with_const = sm.add_constant(X_train)  # Dodavanje konstante (intercepta) u model
model_sm = sm.OLS(y_train, X_with_const).fit()

#print(model_sm.summary())

# Iz ovoga sam uvideo da je moguce da se negde u modelu desila multikolinearnost jer je Cond. No. preko 30
# Zbog toga cu koristiti seaborn da napravim heatmapu korelacija izmedju atributa
corr = X_train.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Heatmap korelacija")
plt.show()

# Iz heatmape se vidi da nema jake korelacije izmedju atributa sto znaci da multikolinearnost nije problem
# Ali Cond. No. je i dalje visok i zato cu standardizovati podatke i ponovo napraviti model

scaler = StandardScaler()
X_scaled_train = scaler.fit_transform(X_train)
X_scaled_test = scaler.transform(X_test)

X_scaled_test = pd.DataFrame(X_scaled_test, columns=X_test.columns, index=X_test.index)
X_scaled_train = pd.DataFrame(X_scaled_train, columns=X_train.columns, index=X_train.index)
X_scaled_with_const = sm.add_constant(X_scaled_train)

model_scaled = sm.OLS(y_train, X_scaled_with_const).fit()
#print(model_scaled.summary())

# Resili smo problem visokog Cond. No. sada su svi podaci kako treba, sledece je da probamo da izbacimo atribute koji nisu znacajni (hour jer P>|t| > 0.05) i dodamo nove promenljive
X_reduced_test = X_scaled_test.drop(columns=['hour'])
X_reduced_train = X_scaled_train.drop(columns=['hour'])
X_reduced_with_const = sm.add_constant(X_reduced_train)
model_reduced = sm.OLS(y_train, X_reduced_with_const).fit()
#print(model_reduced.summary())
# Sada vidimo da su svi atributi znacajni (P>|t| < 0.05)

X_reduced_train['is_weekend'] = (X['day_of_week'].isin([5, 6])).astype(int)
X_reduced_train['is_rush_hour'] = (((X['hour'] >= 7) & (X['hour'] <= 9)) | ((X['hour'] >= 16) & (X['hour'] <= 18))).astype(float)

X_reduced_test['is_weekend'] = (X['day_of_week'].isin([5, 6])).astype(int)
X_reduced_test['is_rush_hour'] = (((X['hour'] >= 7) & (X['hour'] <= 9)) | ((X['hour'] >= 16) & (X['hour'] <= 18))).astype(float)


X_final_with_const = sm.add_constant(X_reduced_train)
model_final = sm.OLS(y_train, X_final_with_const).fit()
print(model_final.summary())

X_reduced_test_with_const = sm.add_constant(X_reduced_test)
y_pred_ols = model_final.predict(X_reduced_test_with_const)

# Pravljenje Decision Tree modela
dt_model = DecisionTreeRegressor(random_state=42, max_depth=10, min_samples_split=20, min_samples_leaf=10)
dt_model.fit(X_reduced_train, y_train)

# Za predikciju koristimo test skup sa zavrsnim kolonama (X_reduced)
y_pred_dt = dt_model.predict(X_reduced_test)

r2_dt = r2_score(y_test, y_pred_dt)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
sse_dt = np.sum((y_test - y_pred_dt) ** 2)

print("Decision Tree Model rezultati:")
print("R^2 (koeficijent determinacije):", r2_dt)
print("RMSE (koren srednje kvadratne greške):", rmse_dt)
print("SSE (suma kvadrata grešaka):", sse_dt)
print("_______________________________")

# Decision Tree model je dao bolje rezultate nego ocekivane u ovom momentu zbog dodavanja novih kolona koje su
# podatke ucinile nelinearnim sto je bitno kod Decision Tree modela.

# Računanje reziduala (grešaka)
residuals = y_test - y_pred_dt

# Prikaz histograma
plt.figure(figsize=(8,5))
plt.hist(residuals, bins=50, color='skyblue', edgecolor='white')
plt.title('Histogram reziduala – Decision Tree model', color='white')
plt.xlabel('Greška (stvarna - predviđena cena)', color='white')
plt.ylabel('Broj vožnji', color='white')
plt.grid(alpha=0.3)
plt.gca().set_facecolor('black')
plt.show()

# Ridge regresija

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_reduced_train, y_train)

y_pred_ridge = ridge_model.predict(X_reduced_test)

r2_ridge = r2_score(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
sse_ridge = np.sum((y_test - y_pred_ridge) ** 2)

print("Ridge Regression Model rezultati:")
print("R^2 (koeficijent determinacije):", r2_ridge) 
print("RMSE (koren srednje kvadratne greške):", rmse_ridge)
print("SSE (suma kvadrata grešaka):", sse_ridge)
print("_______________________________")

# Lasso regresija

lasso_model = Lasso(alpha=0.1, random_state=42)
lasso_model.fit(X_reduced_train, y_train)

y_pred_lasso = lasso_model.predict(X_reduced_test)

r2_lasso = r2_score(y_test, y_pred_lasso)
rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
sse_lasso = np.sum((y_test - y_pred_lasso) ** 2)

print("Lasso Regression Model rezultati:")
print("R^2 (koeficijent determinacije):", r2_lasso)
print("RMSE (koren srednje kvadratne greške):", rmse_lasso)
print("SSE (suma kvadrata grešaka):", sse_lasso)


plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred_ols, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("OLS Linear Regression")
plt.xlabel("Stvarna cena")
plt.ylabel("Predikovana cena")

plt.subplot(2, 2, 2)
plt.scatter(y_test, y_pred_dt, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("Decision Tree")
plt.xlabel("Stvarna cena")
plt.ylabel("Predikovana cena")

plt.subplot(2, 2, 3)
plt.scatter(y_test, y_pred_ridge, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("Ridge Regression")
plt.xlabel("Stvarna cena")
plt.ylabel("Predikovana cena")

plt.subplot(2, 2, 4)
plt.scatter(y_test, y_pred_lasso, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("Lasso Regression")
plt.xlabel("Stvarna cena")
plt.ylabel("Predikovana cena")

plt.tight_layout()
plt.show()

# 2. Bar chart za metrike R^2 i RMSE
metrics = {
    'R^2': [
        r2_score(y_test, y_pred_ols),
        r2_score(y_test, y_pred_dt),
        r2_score(y_test, y_pred_ridge),
        r2_score(y_test, y_pred_lasso)
    ],
    'RMSE': [
        np.sqrt(mean_squared_error(y_test, y_pred_ols)),
        np.sqrt(mean_squared_error(y_test, y_pred_dt)),
        np.sqrt(mean_squared_error(y_test, y_pred_ridge)),
        np.sqrt(mean_squared_error(y_test, y_pred_lasso))
    ]
}

models = ['OLS', 'Decision Tree', 'Ridge', 'Lasso']

# R^2
plt.figure(figsize=(8,5))
plt.bar(models, metrics['R^2'], color=['blue','green','orange','red'])
plt.title("Poređenje R^2 metrika")
plt.ylabel("R^2")
plt.show()

# RMSE
plt.figure(figsize=(8,5))
plt.bar(models, metrics['RMSE'], color=['blue','green','orange','red'])
plt.title("Poređenje RMSE metrika")
plt.ylabel("RMSE")
plt.show()
