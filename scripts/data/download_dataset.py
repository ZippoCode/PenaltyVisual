import argparse
import os
from dotenv import load_dotenv
from roboflow import Roboflow

from penalty_visual.config.config import Config, add_config_option

parser = argparse.ArgumentParser(description='Download the YOLO dataset from Roboflow')
add_config_option(parser)
save_path = str(Config.from_yaml(parser.parse_args().config).paths.yolo_dataset_dir)

load_dotenv()
roboflow_api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=roboflow_api_key)
project = rf.workspace("penaltyvision").project("penalty-kick-visual-tfbmd")
version = project.version(4)

os.makedirs(save_path, exist_ok=True)
dataset = version.download("yolov11", location=save_path, overwrite=True)
