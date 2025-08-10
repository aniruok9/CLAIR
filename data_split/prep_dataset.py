# Download all domains from domainnet dataset here: http://ai.bu.edu/M3SDA/
from pathlib import Path
import shutil
from tqdm import tqdm

def main(source_folder, dest_folder):
    root = Path(__file__).parent.parent
    
    dest_folder = root / dest_folder
    source_folder = root / source_folder
    dest_folder.mkdir(exist_ok=True, parents=True)
    
    with open(root / 'data_split' / 'domainnet_test_split.txt', 'r') as fid:
        test_split = [x.strip() for x in fid]
    with open(root / 'data_split' / 'domainnet_train_split.txt', 'r') as fid:
        train_split = [x.strip() for x in fid]
        
    for domain in ['clipart', 'infograph', 'painting', 'quickdraw', 'real', 'sketch']:
        for st, split in [('train', train_split), ('test', test_split)]:
            sub_dest_path = dest_folder / domain / st
            sub_dest_path.mkdir(parents=True)
            for cat in split:
                source_path = source_folder / domain / cat
                dest_path = sub_dest_path / cat
                
                assert source_path.exists()
                print(source_path, ' -> ', dest_path)
                shutil.copytree(source_path, dest_path)
                
            

if __name__ == '__main__':
    # input paths here w.r.t root directory
    main('raw_temp', 'data/domainnet/domainnet')