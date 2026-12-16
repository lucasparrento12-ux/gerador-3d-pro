import base64
import io
import modal

app = modal.App("lj-gerador-3d-pro")

# Troque pela senha que você vai colocar no app (ou deixe "" para sem senha)
SENHA_API = "MINHA_SENHA_3D"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "diffusers",
        "transformers",
        "accelerate",
        "trimesh",
        "scipy",
        "fast-simplification",
        "rembg",
        "onnxruntime",
        "pillow",
        "fastapi[standard]",
        "git+https://github.com/Tencent/Hunyuan3D-2.git",
    )
)


def preparar_stl_profissional(mesh, altura_mm=50.0, max_faces=100000, corte_base_mm=0.4):
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    # Remove peças soltas minúsculas
    partes = mesh.split(only_watertight=False)
    if len(partes) > 1:
        partes.sort(key=lambda m: len(m.faces), reverse=True)
        mesh = partes[0]

    # Corrige normais e fecha buracos
    mesh.merge_vertices()
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    # Escala para a altura exata em milímetros
    z_min, z_max = mesh.bounds[0][2], mesh.bounds[1][2]
    altura_atual = z_max - z_min
    if altura_atual > 0:
        mesh.apply_scale(float(altura_mm) / float(altura_atual))

    # Centraliza X/Y e apoia em Z = 0
    mesh.apply_translation([
        -mesh.centroid[0],
        -mesh.centroid[1],
        -mesh.bounds[0][2],
    ])

    # Corte plano na base para aderência na mesa
    if corte_base_mm > 0:
        cortada = mesh.slice_plane(
            plane_origin=[0, 0, corte_base_mm],
            plane_normal=[0, 0, 1],
            cap=True,
        )
        if cortada is not None and len(cortada.faces) > 100:
            mesh = cortada
            mesh.apply_translation([0, 0, -mesh.bounds[0][2]])

    # Reduz triângulos mantendo os detalhes
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)

    trimesh.repair.fix_normals(mesh)
    return mesh


@app.cls(gpu="A10G", image=image, timeout=300, scaledown_window=60)
class Gerador3DPro:
    @modal.enter()
    def carregar(self):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2"
        )

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Header, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from PIL import Image
        from rembg import remove

        web_app = FastAPI()
        web_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @web_app.post("/")
        def gerar(data: dict, x_api_key: str = Header(default="")):
            if SENHA_API and x_api_key != SENHA_API:
                raise HTTPException(status_code=401, detail="Senha inválida")

            img_bytes = base64.b64decode(data["image_base64"])
            img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

            if data.get("remover_fundo", True):
                img = remove(img)

            mesh = self.pipeline(
                image=img,
                num_inference_steps=int(data.get("passos", 40)),
            )[0]

            mesh = preparar_stl_profissional(
                mesh,
                altura_mm=float(data.get("altura_mm", 50.0)),
                max_faces=int(data.get("max_faces", 100000)),
                corte_base_mm=float(data.get("corte_base_mm", 0.4)),
            )

            stl_buf = io.BytesIO()
            mesh.export(stl_buf, file_type="stl")

            return {
                "ok": True,
                "watertight": bool(mesh.is_watertight),
                "faces": len(mesh.faces),
                "dimensoes_mm": [round(float(x), 1) for x in mesh.extents],
                "stl_base64": base64.b64encode(stl_buf.getvalue()).decode("utf-8"),
            }

        return web_app

