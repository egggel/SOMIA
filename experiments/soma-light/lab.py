"""Local Light Lab for the experimental z002 core and highlight controls."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import threading
from urllib.parse import urlsplit

import numpy as np
import tifffile

from calibration_lab.light import BACKGROUND_BLEND_PADDING, crop_statistics, open_manifest, png

import renderer as model

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"calibration_lab/light.html").is_file())
WEB = ROOT/"calibration_lab"
ROUTE = "/core-light"
SCENE = model.SCENE
PRESET = SCENE["defaults"]

# name, label, lower bound, upper bound, slider step, default, unit
CONTROLS = (
    ("core_uplift", "Подсветка тёмного центра", 0., .8, .02,
     SCENE["core_uplift"], ""),
    ("transition_shift", "Сдвиг внутреннего перехода наружу", -.2, .15, .01, 0., ""),
    ("transition_softness", "Мягкость внутреннего перехода", .5, 5., .1, 1., "×"),
    ("outer_width", "Ширина внешнего спада", .65, 1.6, .05, 1., "×"),
    ("cell_light", "Общая яркость сом", .5, 2., .05, 1., "×"),
    ("arc_strength", "Сила эмпирических дуг", .5, 2., .05, 1., "×"),
    ("group_gain", "Усиление ярких групп", 1., 7., .1, PRESET["hot"], "×"),
    ("halo_fraction", "Доля яркого света в ореоле", 0., .85, .05, PRESET["spill"][0], ""),
    ("halo_sigma", "Радиус ореола", .25, 6., .1, PRESET["spill"][1], "px · σ"),
    ("halo_threshold", "Порог появления ореола", .5, 2.5, .05, 1., "×"),
    ("white_noise", "Белое пиксельное зерно", 0., 22., .5, PRESET["noise"], "ADU · σ"),
)
DEFAULTS = {name: start for name, _, _, _, _, start, _ in CONTROLS}


class CoreLab:
    def __init__(self, artifacts, pilot, donors):
        self.preview = open_manifest(artifacts/"dexter/no-added-background/manifest.json")
        if str(self.preview.seed) != SCENE["seed"]:
            raise ValueError("Seed исходной сцены не совпал с зафиксированным.")
        self.base_params = np.asarray(SCENE["model_parameters"])
        with np.load(artifacts/"dexter/empirical-width/inward/brightness/locked-width-assignments.npz") as assigned:
            np.testing.assert_array_equal(assigned["centers_yx"], self.preview.centers)
            self.midpoints = assigned["inner_midpoint"].copy()
        self.curves, _ = model.assignments(self.preview, *model.indices(self.preview, pilot), pilot, donors)
        self.score, hotspots = model.hotspot_scores(self.preview)
        if hotspots != SCENE["hotspot_centers"]:
            raise ValueError("Координаты ярких групп изменились.")
        self.white = np.random.default_rng(SCENE["noise_seed"]).standard_normal(
            self.preview.reference.shape, dtype=np.float32)
        self.synthetic_geometry = (self.preview.centers, *self.preview.geometry.values())
        self.lock = threading.Lock()
        self._metadata = self.preview.metadata() | dict(
            defaults=DEFAULTS, default_crop=0, can_apply=False,
            crops=[{"label":label,"y":y,"x":x,"height":h,"width":w}
                   for label,(y,x,h,w) in SCENE["crops"]],
            controls=[dict(name=name,label=label,min=lo,max=hi,step=step,unit=unit)
                      for name,label,lo,hi,step,_,unit in CONTROLS],
        )

        self.baseline = np.rint(self._image(None, tuple(DEFAULTS.values()), True)).astype(np.uint16)

    def validate(self, data, *, full=False):
        if not isinstance(data, dict):
            raise ValueError("Ожидается JSON с настройками.")
        supplied = data.get("settings", {})
        if not isinstance(supplied, dict):
            raise ValueError("Параметры должны быть объектом JSON.")
        if set(supplied).difference(DEFAULTS):
            raise ValueError("В запросе есть неизвестный параметр.")
        settings = {}
        for key, label, lo, hi, _, default, _ in CONTROLS:
            value = supplied.get(key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo<=value<=hi:
                raise ValueError(f"Значение вне диапазона: {label}.")
            settings[key] = float(value)
        noise = data.get("noise", True)
        if type(noise) is not bool:
            raise ValueError("Параметр зерна должен быть логическим.")
        crop = data.get("crop")
        if not full:
            if not isinstance(crop, (tuple,list)) or len(crop)!=4 or any(type(p) is not int for p in crop):
                raise ValueError("Кроп задаётся целыми y, x, высотой и шириной.")
            y,x,h,w = crop
            ih,iw = self.preview.reference.shape
            if not (0<=y and 0<=x and 16<=h<=256 and 16<=w<=256 and y+h<=ih and x+w<=iw):
                raise ValueError("Кроп выходит за границы или его размер вне диапазона 16–256 px.")
        return None if full else tuple(crop), settings, noise

    @lru_cache(maxsize=8)
    def _image(self, crop, values, noise):
        settings = dict(zip(DEFAULTS,values))
        params = self.base_params.copy()
        params[1] *= settings["transition_softness"]
        params[3] *= settings["outer_width"]
        midpoints = np.clip(self.midpoints+settings["transition_shift"], .15, model.PEAK-.006)
        curves = self.curves**settings["arc_strength"]
        hot_settings = dict(hot=settings["group_gain"],global_gain=settings["cell_light"],
                            spill=(settings["halo_fraction"],settings["halo_sigma"]),
                            noise=settings["white_noise"])
        # Precompute the stock nominal light outside the experimental patches.
        if crop:
            y,x,h,w = crop
            pad = BACKGROUND_BLEND_PADDING+math.ceil(4*settings["halo_sigma"])
            y0,x0 = max(0,y-pad),max(0,x-pad)
            y1,x1 = min(self.preview.reference.shape[0],y+h+pad),min(self.preview.reference.shape[1],x+w+pad)
            self.preview.nominal((y0,x0,y1-y0,x1-x0))
        else:
            self.preview.nominal((0,0,*self.preview.reference.shape))
        return model.render(
            self.preview,params,curves,midpoints,self.score,self.white,hot_settings,
            SCENE["halo_threshold"]*settings["halo_threshold"],
            core_adjustment=model.adjustment(params,settings["core_uplift"]),
            crop=crop,include_noise=noise,
        )[0]

    def render(self, data, *, full=False):
        crop,settings,noise = self.validate(data,full=full)
        with self.lock:
            current = np.rint(self._image(crop,tuple(settings.values()),noise)).astype(np.uint16)
        if full:
            stream = io.BytesIO()
            tifffile.imwrite(stream,current)
            return stream.getvalue()
        y,x,h,w = crop
        region = np.s_[y:y+h,x:x+w]
        images = self.preview.reference[region],self.baseline[region],current
        limits = np.percentile(images[0],[2,98])
        geometries = self.preview.real_geometry,self.synthetic_geometry,self.synthetic_geometry
        stats = [crop_statistics(image,crop,geometry) for image,geometry in zip(images,geometries)]
        target = stats[0]["profile"]
        for result in stats:
            result["profile_error"] = None
            if result is not stats[0] and target and result["profile"]:
                mask = np.asarray(target["radius"])<=1.5
                diff = (np.asarray(result["profile"]["adu"])-target["adu"])[mask]
                result["profile_error"] = float(np.sqrt(np.mean(diff**2)))
        return dict(images=[png(img,limits) for img in images],stats=stats,settings=settings)


def page():
    return (WEB/"light.html").read_text().replace(
        "Настройка свечения сом","Light Lab · центр и засветы"
    ).replace(
        '<a href="/">BebraFish</a>','<span>BebraFish · fish001/z002</span>'
    ).replace(
        "Исходный рендер","Подогнанный ×3"
    ).replace(
        'id="save" type="button">Скачать настройки</button>',
        'id="save" type="button">Скачать настройки</button>\n'
        '          <button id="download-full" type="button">Скачать полный TIFF</button>'
    ).replace(
        '</main>', '</main>\n<script type="module" src="/core-light-export.js"></script>'
    ).replace(
        '<option selected>96</option><option>128</option><option>192</option>',
        '<option>96</option><option>128</option><option>160</option><option selected>192</option>'
    ).replace(
        "Показать зерно сохранённой сцены","Показать исходное зерно сцены"
    )


def javascript():
    return (WEB/"light.js").read_text().replace(
        "[64, 96, 128, 192]","[64, 96, 128, 160, 192]"
    ).replace(
        "if (dropdown.value !== 'custom') selectCrop();",
        """if (dropdown.value !== 'custom') {
      const selected = scene.crops[Number(dropdown.value)];
      if ([64, 96, 128, 160, 192].includes(selected?.width)) byId('size').value = selected.width;
      selectCrop();
    }"""
    ).replace("link.download = 'soma-light-settings.json'","link.download = 'core-light-settings.json'")


class Handler(BaseHTTPRequestHandler):
    def send(self, code, mime, payload, extra=None):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(payload)))
        self.send_header("Cache-Control","no-store")
        if extra:
            self.send_header(*extra)
        self.end_headers()
        self.wfile.write(payload)

    def json(self, code, data):
        self.send(code,"application/json",json.dumps(data,ensure_ascii=False,allow_nan=False).encode())

    def trusted(self):
        host=f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host")==host and self.headers.get("Origin") in (None,f"http://{host}")

    def do_GET(self):
        if not self.trusted():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path=="/":
            return self.send(302,"text/plain",b"",("Location",ROUTE))
        if path==ROUTE:
            return self.send(200,"text/html; charset=utf-8",page().encode())
        if path==ROUTE+"/data":
            return self.json(200,self.server.lab._metadata)
        if path=="/light.js":
            return self.send(200,"text/javascript; charset=utf-8",javascript().encode())
        if path=="/light.css":
            return self.send(200,"text/css",(WEB/"light.css").read_bytes())
        if path=="/core-light-export.js":
            return self.send(200,"text/javascript",(HERE/"export.mjs").read_bytes())
        self.send_error(404)

    def do_POST(self):
        if not self.trusted():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path not in (ROUTE+"/data",ROUTE+"/tiff"):
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length",0))
            if not 0<length<32768:
                raise ValueError("Неверный размер запроса.")
            data = json.loads(self.rfile.read(length))
            result = self.server.lab.render(data,full=path.endswith("/tiff"))
        except (ValueError,OverflowError) as error:
            return self.json(400,{"error":str(error)})
        if path.endswith("/tiff"):
            return self.send(200,"image/tiff",result,
                             ("Content-Disposition",'attachment; filename="fish001-z002-core-light.tiff"'))
        self.json(200,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8878)
    parser.add_argument("--artifacts", type=Path, default=ROOT/"outputs/figure5lm_core_fit")
    parser.add_argument("--pilot", type=Path, default=ROOT/"outputs/figure5lm_pilot")
    parser.add_argument("--donors", type=Path,
                        default=ROOT/"outputs/figure5lm_author_centers/empirical-soma/donor-bank.npz")
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.lab=CoreLab(args.artifacts, args.pilot, args.donors)
        print(f"http://127.0.0.1:{args.port}{ROUTE}",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
