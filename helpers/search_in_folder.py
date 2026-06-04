import os

def search_in_folder(path:str, is_sub_folder:bool = True, extension:str =".wav"):
    os.chdir(path)
    if is_sub_folder:
        filtered_list_dir= [os.path.join(os.getcwd(), folder) for folder in os.listdir() if os.path.isdir(folder)]
    else:
        filtered_list_dir = [path]
    tracks = []
    for folder in filtered_list_dir:
        track_files = [os.path.join(folder, file) for file in os.listdir(folder) if file.endswith(extension)]
        tracks.extend(track_files)
    return tracks
