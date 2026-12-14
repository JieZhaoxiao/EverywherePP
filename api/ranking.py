"""Build the clean-image ranking request offline. The benchmark uses the archived cache."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import numpy as np
from EverywherePP.dataset import clean_pixels

BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
HERE = Path(__file__).resolve().parent
PROMPT = (HERE / "prompt.txt").read_text(encoding="utf-8").rstrip("\n")
SYSTEM = (HERE / "system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")

def masks_numpy(g,geometry):
    assert 3<=g<=7 and geometry in ['window','cell']
    region=np.zeros((g*g,1,224,224),dtype=np.float32)
    for k in range(g*g):
        if geometry=='window':
            size=round(448/g);cy,cx=(k//g+.5)*224/g,(k%g+.5)*224/g
            top=max(0,min(224-size,round(cy-size/2)));left=max(0,min(224-size,round(cx-size/2)))
            region[k,0,top:top+size,left:left+size]=1
        else:
            # The unchanged original masks() uses floor-sized cells; remainder pixels stay masked.
            size=224//g;top=(k//g)*size;left=(k%g)*size
            region[k,0,top:top+size,left:left+size]=1
    return region

def montage(row, g=4, geometry="window", font_path=None):
    from PIL import Image,ImageDraw,ImageFont
    clean = clean_pixels(row["filename"])
    region=masks_numpy(g,geometry);gap=4;label=24;tile=224
    image=Image.new('RGB',(g*(tile+gap)+gap,g*(tile+label+gap)+gap),(255,255,255));draw=ImageDraw.Draw(image)
    try:
        font=ImageFont.truetype(font_path or "DejaVuSans-Bold.ttf",18)
    except OSError:
        font=ImageFont.load_default(size=18)
    mean=np.array([.485,.456,.406],dtype=np.float32)[None,None,:]
    for k,m in enumerate(region):
        rgb=np.rint((clean.astype(np.float32)/255*m[0,:,:,None]+(1-m[0,:,:,None])*mean)*255).clip(0,255).astype(np.uint8)
        left=gap+(k%g)*(tile+gap);top=gap+(k//g)*(tile+label+gap)
        draw.text((left+4,top),str(k),fill=(0,0,0),font=font)
        image.paste(Image.fromarray(rgb),(left,top+label))
    return image


def request_for(row, font_path=None):
    class_names = json.loads((HERE / "class_names.json").read_text(encoding="utf-8"))
    prompt = PROMPT.format(original_class=class_names[str(row["label"])], num_views_minus_one=15)
    buffer = BytesIO()
    montage(row, font_path=font_path).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return dict(model=os.environ.get("API_MODEL", ""), temperature=0, max_tokens=1024, enable_thinking=False,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": [
                              {"type": "text", "text": prompt},
                              {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}]}])


def parse_response(content):
    result = json.loads(content)
    if not isinstance(result, dict) or set(result) != {"ranking"}:
        raise ValueError("Expected a JSON object containing only ranking")
    rank = result["ranking"]
    if not isinstance(rank, list) or not all(type(i) is int for i in rank) or sorted(rank) != list(range(16)):
        raise ValueError("Expected all 16 local view IDs exactly once")
    return rank
