# Робота з API Open-Meteo: пошук міста і поточна погода.
# Тільки тут є requests, main.py отримує або результат, або WeatherError.

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

TIMEOUT = (3, 10)  # 3 с на з'єднання, 10 с на відповідь


class WeatherError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.message = message
        self.status = status  # який код повернути клієнту


class CityNotFound(WeatherError):
    def __init__(self, city):
        super().__init__(f"Місто «{city}» не знайдено", 404)


def _get(url, params):
    try:
        resp = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.Timeout:
        raise WeatherError("Сервіс погоди не відповідає, спробуйте пізніше", 504)
    except requests.RequestException:
        raise WeatherError("Немає з'єднання із сервісом погоди", 503)

    if resp.status_code >= 500:
        # проблема на боці сервера, можна спробувати пізніше
        raise WeatherError("Сервіс погоди тимчасово недоступний", 503)
    if resp.status_code >= 400:
        # помилка в нашому запиті, повтор не допоможе
        print("Open-Meteo error:", resp.status_code, resp.text[:200])
        raise WeatherError("Сервіс погоди не прийняв запит", 502)

    try:
        return resp.json()
    except ValueError:
        raise WeatherError("Сервіс погоди повернув некоректну відповідь", 502)


def find_city(name):
    name = (name or "").strip()
    if not name:
        raise WeatherError("Введіть назву міста", 400)

    data = _get(GEOCODING_URL, {"name": name, "count": 1, "language": "uk"})

    # якщо місто не знайдено, поля results немає взагалі
    results = data.get("results") if isinstance(data, dict) else None
    if not results:
        raise CityNotFound(name)

    try:
        city = results[0]
        return {
            "name": city["name"],
            "country": city.get("country"),
            "lat": float(city["latitude"]),
            "lon": float(city["longitude"]),
        }
    except (KeyError, TypeError, ValueError, IndexError):
        raise WeatherError("Некоректна відповідь геокодування", 502)


def get_current_weather(city):
    place = find_city(city)

    data = _get(FORECAST_URL, {
        "latitude": place["lat"],
        "longitude": place["lon"],
        "current": "temperature_2m,wind_speed_10m",
        "timezone": "auto",
    })

    try:
        current = data["current"]
        units = data.get("current_units", {})
        return {
            "city": place["name"],
            "country": place["country"],
            "temperature": current["temperature_2m"],
            "temperature_unit": units.get("temperature_2m", "°C"),
            "wind_speed": current["wind_speed_10m"],
            "wind_speed_unit": units.get("wind_speed_10m", "km/h"),
            "time": current.get("time"),
        }
    except (KeyError, TypeError, AttributeError):
        raise WeatherError("У відповіді немає даних про погоду", 502)
