from modelscope import snapshot_download

if __name__ == "__main__":
    
    print(snapshot_download(
        "OpenBMB/MiniCPM-o-4_5",
        local_dir="/models/MiniCPM-o-4_5",
    ))