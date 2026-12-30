import bpy
from pathlib import Path

blend_path = r"d:\Gemini\kuroneko_3d\blender\kuroneko_refined.blend"
glb_path = r"d:\Gemini\kuroneko_3d\web\assets\kuroneko_refined.glb"
rgh_path = r"d:\Gemini\kuroneko_3d\blender\textures\kuroneko_roughness_refined.png"

bpy.ops.wm.open_mainfile(filepath=blend_path)

# Reload refined roughness texture into Material_0
mat = bpy.data.materials.get("Material_0")
if mat and mat.use_nodes:
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image and 'roughness' in n.image.name.lower():
            n.image.filepath = rgh_path
            n.image.reload()
            n.image.colorspace_settings.name = 'Non-Color'
            print("Reloaded tuned roughness map:", n.image.name)

# Re-pack and re-save blend
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=blend_path)

# Export ONLY the refined figurine, sculpted roses, and collector pedestal
export_names = [
    "Kuroneko_Figurine",
    "Detail_Collar_Rose",
    "Detail_Head_Rose",
    "Pedestal_Base",
    "Pedestal_Gold_Ring",
    "Pedestal_Medallion",
    "Pedestal_Lavender_Ring",
]
bpy.ops.object.select_all(action='DESELECT')
selected = []
for name in export_names:
    obj = bpy.data.objects.get(name)
    if obj:
        obj.hide_viewport = False
        obj.select_set(True)
        selected.append(name)

print("Exporting objects:", selected)
bpy.ops.export_scene.gltf(
    filepath=glb_path,
    export_format='GLB',
    use_selection=True,
    export_yup=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials='EXPORT',
    export_image_format='AUTO',
)
sz = Path(glb_path).stat().st_size
print(f"SUCCESS: Exported {glb_path} ({sz:,} bytes / {sz/1024/1024:.2f} MB)")
