import datetime
import pytz
from os import path, makedirs
from src.config import log_activate


def create_log_directory(log_path):
    if not path.exists(log_path):
        makedirs(log_path)

def get_current_time_in_brazil():
    brazil_tz = pytz.timezone('America/Sao_Paulo')
    brazil_time = datetime.datetime.now(brazil_tz)
    formatted_time = brazil_time.strftime("%d-%m_%H:%M")
    return formatted_time

def log(*args, **kwargs):
    if not log_activate:
        return

    message = ""

    for arg in args:
        message += str(arg) + " "

    for key, value in kwargs.items():
        message += f"{key}: {value} "

    print(f"[LOG]: {message.strip()}")
