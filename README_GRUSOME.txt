GRUSome swarm steps to run the code with trained weights and reproduce results
Trained weights provided are for 10 robots on 20 × 20 maps same as our report

Link to training weights: https://gtvault-my.sharepoint.com/my?id=%2Fpersonal%2Fnmcauley3%5Fgatech%5Fedu%2FDocuments%2FAE%5F8803%5FDataSet&share=cgonACCymaubQLe6%2DJukfs2SEgUD57lnFuJr6HfZit7Ue0J4sw&ovuser=482198bb%2Dae7b%2D4b25%2D8b7a%2D6d7f32faa083%2Cnmcauley3%40gatech%2Eedu&TeamsCID=4e000f46%2D52fc%2D4972%2Da976%2D3435d07d59c8&OR=Teams%2DHL&CT=1797471274390&clickparams=eyJBcHBOYW1lIjoiVGVhbXMtRGVza3RvcCIsIkFwcFZlcnNpb24iOiI1MC8yNjExMDEwMDcyNiIsIkhhc0ZlZGVyYXRlZFVzZXIiOmZhbHNlfQ%3D%3D&cidOR=SPO

Steps to Run:
    1. Clone the Branch 
    2. Create the Python enviorment 
        conda create -y -n grusome -c conda-forge --override-channels "python=3.8.*=*_cpython" pip
        conda activate grusome
        pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 -f https://download.pytorch.org/whl/torch_stable.html
        pip install "numpy==1.23.5" "scipy<1.11" "matplotlib<3.8" easydict tensorboardX tensorboard pyyaml \
        scikit-image scikit-learn pandas hashids torchsummaryX opencv-python-headless hdf5storage Pillow imageio-ffmpeg
        python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    3. Untar the attached training weights (Must be done in the cloned repo) 
        tar xzf /path/to/grusome_test_package.tar.gz
        ls Data
        ls Data/*/experiments/*/K3_HS0/*/checkpoints
    4. Set up the test parameters and flags 
        RUN=GRU_Jam_replicate_results # What you want the run to be called
        ID=$(ls Data/$RUN/experiments/dcpOEjamGRU_map20x20_rho1_10Agent/K3_HS0)
        read TR TE VA < Data/FullCBS_R5/split_counts.txt
        MODEL="--map_density 1 --map_w 20 --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 --commR 5 --GSO_mode dist_GSO --guidance Project_G --CNN_mode Default --batch_numAgent --use_GRU --gru_when_jammed --run_dir $RUN"
        TEST="--mode test --test_general --log_time_trained $ID --trained_map_w 20 --trained_map_density 1 --list_map_w 20 --list_agents 10 --list_num_testset $TE --action_select exp_multinorm --test_num_processes 2"
        JAM="--jam_mode zone --jam_num_zones 5 --jam_zone_radius 3 --jam_seed 0"
        echo "model $ID, $TE test cases"
    5. Make log directory (Must be done in the cloned repo) 
        mkdir -p logs
    6. Run a test with no jamming       
        python main.py configs/gru_jam_cbs_r5.json $TEST --best_epoch $MODEL 2>&1 | tee logs/test_clean.log
    7. Run a test with the same jamming as our report (5 jammers with a radius of 3 and probaility of 50%)
        python main.py configs/gru_jam_cbs_r5.json $TEST --best_epoch $MODEL $JAM --jam_zone_prob 0.5 2>&1 | tee logs/test_p0.5.log
    8. Jump with joy and look at your results 
        grep -H -A1 "Accurracy" logs/test_*.log