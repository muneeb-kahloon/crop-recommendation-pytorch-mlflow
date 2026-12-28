"""Validated weather retrieval and rule-based agricultural advisory."""
import os

import requests
from pydantic import BaseModel, Field, ValidationError


class WeatherDataSchema(BaseModel):
    city: str
    temperature: float = Field(ge=-50.0, le=60.0)
    humidity: float = Field(ge=0.0, le=100.0)
    wind_speed: float = Field(ge=0.0)
    description: str


def validate_weather_payload(data_dict):
    return WeatherDataSchema(**data_dict).model_dump()


def _get_openweather_api_key():
    """Read the key from environment variables or Streamlit Cloud secrets."""
    for env_name in ("OPENWEATHER_API_KEY", "OPEN_WEATHER_API_KEY"):
        value = os.getenv(env_name, "").strip()
        if value:
            return value

    try:
        import streamlit as st

        # Support both root-level secrets and a [weather] TOML section.
        for secret_name in ("OPENWEATHER_API_KEY", "OPEN_WEATHER_API_KEY"):
            value = st.secrets.get(secret_name, "")
            if value:
                return str(value).strip()

        weather_section = st.secrets.get("weather", {})
        if hasattr(weather_section, "get"):
            value = weather_section.get("api_key", "")
            if value:
                return str(value).strip()
    except Exception:
        # Streamlit secrets may not exist during local scripts/tests.
        pass
    return ""


def fetch_live_weather(city_name="Lahore", api_key=None):
    city = str(city_name or "").strip()
    if not city:
        return {"success": False, "error": "Enter a city name, for example Lahore."}

    api_key = str(api_key or _get_openweather_api_key()).strip()
    if not api_key:
        return {
            "success": False,
            "error": (
                "OpenWeather API key is missing. Add OPENWEATHER_API_KEY "
                "to Streamlit Cloud → App settings → Secrets."
            ),
        }

    url = "https://api.openweathermap.org/data/2.5/weather"
    try:
        response = requests.get(
            url,
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=(5, 15),
        )

        if response.status_code == 401:
            return {
                "success": False,
                "error": (
                    "OpenWeather rejected the API key (401 Unauthorized). "
                    "Check that OPENWEATHER_API_KEY is copied correctly and that "
                    "the key is active. Newly created keys may take time to activate."
                ),
            }
        if response.status_code == 404:
            return {
                "success": False,
                "error": f'City "{city}" was not found. Try a city name such as Karachi, Lahore, or Islamabad.',
            }
        if response.status_code == 429:
            return {
                "success": False,
                "error": "OpenWeather request limit reached (429). Please wait and try again.",
            }
        if 500 <= response.status_code < 600:
            return {
                "success": False,
                "error": f"OpenWeather is temporarily unavailable (HTTP {response.status_code}). Please try again later.",
            }
        response.raise_for_status()

        payload = response.json()
        validated = validate_weather_payload({
            "city": payload.get("name", city),
            "temperature": float(payload["main"]["temp"]),
            "humidity": float(payload["main"]["humidity"]),
            "wind_speed": float(payload.get("wind", {}).get("speed", 0.0)),
            "description": payload["weather"][0]["description"].title(),
        })
        validated["success"] = True
        return validated

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "The weather service timed out. Please try again in a moment.",
        }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "Could not connect to OpenWeather. Check the service/network and try again.",
        }
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        return {
            "success": False,
            "error": f"OpenWeather returned HTTP {status}. Check the API key and try again.",
        }
    except (KeyError, IndexError, TypeError, ValueError, ValidationError):
        return {
            "success": False,
            "error": "OpenWeather returned an unexpected weather-data format. Please try again later.",
        }
    except requests.exceptions.RequestException:
        return {
            "success": False,
            "error": "A network error occurred while requesting weather data. Please try again.",
        }


def generate_weather_advisory(
    crop_type="General Crops",
    manual_weather="Normal",
    soil_moisture="Optimal",
    live_weather=None,
    *args,
    **kwargs,
):
    temp = (
        float(live_weather.get("temperature", 25.0))
        if isinstance(live_weather, dict)
        else 25.0
    )
    humidity = (
        float(live_weather.get("humidity", 50.0))
        if isinstance(live_weather, dict)
        else 50.0
    )
    advisories = []

    if temp > 35.0:
        advisories.append(
            f"High temperature detected ({temp:.1f}°C). Monitor crop water needs and heat stress."
        )
    elif temp < 15.0:
        advisories.append(
            f"Cool temperature detected ({temp:.1f}°C). Monitor young plants for cold stress."
        )
    else:
        advisories.append(
            f"Temperature is {temp:.1f}°C; conditions may be suitable for active growth."
        )

    if humidity > 75.0:
        advisories.append(
            f"High humidity ({humidity:.1f}%) can increase fungal disease risk; inspect foliage."
        )
    else:
        advisories.append(
            f"Humidity is {humidity:.1f}%; continue routine crop monitoring."
        )

    if soil_moisture in ("Low", "Dry"):
        advisories.append(
            "Soil moisture is low; check field conditions and plan irrigation if needed."
        )

    return advisories
