> **Fork of [robbiebarrat/art-DCGAN](https://github.com/robbiebarrat/art-DCGAN)** at `43b99ad`, kept so the code still runs in 2026. Changes:
>
> - `main.lua` reads `gpu=0` before loading the CUDA modules, so CPU mode works.
> - `genre-scraper.py` sends a browser User-Agent and retries failed pages.
> - `generate.lua` takes `seed=N` to fix the noise.
>
> The Docker image, data recipe and results are in [tylercope/art-DCGAN-docker](https://github.com/tylercope/art-DCGAN-docker); questions about the fork go to the issues there. Everything below is Robbie Barrat's README. Lines marked **Fork note** are mine.

> **2026 reproduction.** A landscape network trained with this code in November 2026 on the 13,358 landscapes in [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart). Each frame shows the same 16 latent points (`seed=1`, not hand-picked) rendered by the generator saved at that epoch. Training ran for 776 epochs and saved every 25, so the last checkpoint is epoch 775. Barrat's 2017 samples are under "Landscape GAN" below.
>
> ![The same 16 latent points rendered by the generator at epochs 25 to 775](images/2026/landscape_progress.gif)
>
> Trained networks from epoch 775, for non-commercial research use:
>
> - [Generator](https://github.com/tylercope/art-DCGAN/releases/download/landscape-775/landscape_775_net_G.t7) [(CPU)](https://github.com/tylercope/art-DCGAN/releases/download/landscape-775/landscape_775_net_G_cpu.t7)
> - [Discriminator](https://github.com/tylercope/art-DCGAN/releases/download/landscape-775/landscape_775_net_D.t7) [(CPU)](https://github.com/tylercope/art-DCGAN/releases/download/landscape-775/landscape_775_net_D_cpu.t7)
>
> To check a download, `display=0 batchSize=36 seed=1 net=landscape_775_net_G.t7 th generate.lua` reproduces [this grid](https://github.com/tylercope/art-DCGAN-docker/blob/main/results/landscape-775/grid_775.png). The run record, training log and checksums are in [art-DCGAN-docker/results/landscape-775](https://github.com/tylercope/art-DCGAN-docker/tree/main/results/landscape-775).
>
> The abstract-art continuation that Barrat shows under "Resume from checkpoint" is repeated from this network in a fork note there.

<p align="right">
<i>contact: robbiebarrat (at) gmail (dot) com</i>
</p>

# art-DCGAN
Modified version of [Soumith Chintala's torch implementation](https://github.com/soumith/dcgan.torch) of [DCGAN](https://arxiv.org/pdf/1511.06434.pdf) with a focus on generating artworks.

# Examples / Pre-trained networks
Due to the nature of github, and the 100+ MB nature of the pre-trained networks, you'll have to click a link to get the pre-trained models, but it's worth it. Below are some of them and examples of what they can generate. **When using any outputs of the models, credit me. Don't sell the outputs of the pre-trained models, modified or not. If you have any questions email me before doing anything.**

> **Fork note (checked 2026-12-02, signed in to a Google account):** None of the Google Drive links below gives a download. Each line holds two links. The word "Generator" or "Discriminator" links to the file Barrat posted in August 2017 and opens a Google page that offers to request access from its owner. "(CPU)" links to the CPU version Hans Brouwer added in January 2018 and returns 404 / Page Not Found. To use this project, train from scraped data (see below) or supply your own checkpoints. A landscape network trained in 2026 is linked at the top of this page.

### Abstract Landscape GAN
![Batch of Abstract Landscapes](https://raw.githubusercontent.com/robbiebarrat/art-DCGAN/master/abstractlandscapes.png)
#### Download the weights!
There is no download for abstract landscapes, yet. Scroll to the bottom to find out how to train your own from the regular landscapes network (involves switching the dataset towards the end of training).

> **Fork note:** Generators from a 2026 abstract-art continuation of the landscape network are in the [landscape-775-abstract release](https://github.com/tylercope/art-DCGAN/releases/tag/landscape-775-abstract). See the fork note under "Resume from checkpoint".

### Landscape GAN
![Batch of Landscapes](https://raw.githubusercontent.com/robbiebarrat/art-DCGAN/master/images/landscapenet_waifu2x.png)
#### Download the weights!
##### [Generator](https://drive.google.com/open?id=0B-_m9VM1w1bKUFBmV09VOWlmNG8) [(CPU)](https://drive.google.com/open?id=1HqoHuH1cefPN1A9i6j_CjbCuoQy_hpG1)

##### [Discriminator](https://drive.google.com/open?id=0B-_m9VM1w1bKaC1MRkNiMHp0VHM) [(CPU)](https://drive.google.com/open?id=1wz0Ke0TL8J9x2AkfpYTBII0UfO_OPVgH)

### Nude-Portrait GAN
![Batch of Nude-Portraits](https://raw.githubusercontent.com/robbiebarrat/art-DCGAN/master/images/nudenet_waifu2x.png)
#### Download the weights!
##### [Generator](https://drive.google.com/open?id=0B-_m9VM1w1bKdFJkdUFlNFRGRVE) [(CPU)](https://drive.google.com/open?id=1WfGaeEMNgMp355J194NnfRr8TqHSlvVd)

##### [Discriminator](https://drive.google.com/open?id=0B-_m9VM1w1bKUjdrckNQeGZqME0) [(CPU)](https://drive.google.com/open?id=1bOLqlIsXrOYYxfQnwgNQloCy4D0p7bBe)


### Portrait GAN
![Batch of Portraits](https://raw.githubusercontent.com/robbiebarrat/art-DCGAN/master/images/portraitnet_waifu2x.png)
#### Download the weights
##### [Generator](https://drive.google.com/open?id=0B-_m9VM1w1bKUXhmazg2eVF0bTA) [(CPU)](https://drive.google.com/open?id=1Ul9poUdKBSdyb6IAJlSXBP8zVOVpzHBT)

##### [Discriminator](https://drive.google.com/open?id=0B-_m9VM1w1bKMVh4S21BNlhzNEE) [(CPU)](https://drive.google.com/open?id=1KJMUW0sOZ3CRjshCEsJPd76DN4GT6Otv)

## The most notable changes are:
* Doubled image size - now 128x128 instead of 64x64 (added a layer in both networks)

* Ability to resume training from checkpoints (simply pass -netG=[path_to_network], and -netD=[path_to_network]). While this is convenient, it also allows for experimentation with training on one set of images, and then later in training shifting to another set of images. This allows you to train a landscape network, and then shift to abstract for a very short duration to get abstract landscapes (see example below in the "resume from checkpoint" section) - acting like a sort of style transfer for GANs.

* Included a simple shell script that will keep the checkpoints folder reasonably empty - it is meant for leaving running when training a GAN. Default behavior is to keep the most recent 5 checkpoints of both the discriminator and generator for each different experiment name.

* Added a python 3 script (utils/genre-scraper.py) that allows easy image-scraping from wikiart into the format the GAN can draw from.

* Added a script (utils/gpu2cpu.lua) that converts checkpoints trained on a gpu to models that can be used by a cpu.

* The inclusion of multiple pre-trained GAN's (.t7 files) that can generate various types of images, including 128x128 landscape oil paintings, 128x128 nude oil paintings, and others highlighted below.

## Usage:
### Prerequisites:
See [INSTALL.md](INSTALL.md)

### General Usage:
The usage is identical to Soumith's - with the exception of loading from a checkpoint, and the fact that an artwork scraper is included with this project.

### Scraping Images from Wikiart
> **Fork note:** the text below describes the older script in `utils/`. The patched scraper is `genre-scraper.py` in the repository root. It needs `beautifulsoup4` and `lxml`, and takes flags:
>
> ```
> mkdir -p data
> python3 genre-scraper.py --genre landscape --output_dir data
> ```
>
> Images are saved to `data/landscape/`; train with `DATA_ROOT=data`. WikiArt's genre listings now stop at about 3,600 works (a landscape scrape in November 2026 returned 3,585), so a larger corpus needs another source. [art-DCGAN-docker](https://github.com/tylercope/art-DCGAN-docker) uses the Hugging Face copy of WikiArt.

`genre-scraper.py` will allow you to scrape artworks from wikiart based on their genres. The usage is quite simple.
In `genre-scraper.py` there is a variable called `genre_to_scrape` - simply change that to any of the genre's listed on [this page](https://www.wikiart.org/en/paintings-by-genre/), or to any of the values in the huge list of comments right after `genre_to_scrape` is defined.

Run the program with python3 and a folder with the name of your genre will be created, with a subdirectory "images/" containing all of the jpgs. Point your GAN to the directory with the name of your genre (so if I did landscapes, i'd just change `genre_to_scrape` to "landscape", and then run my GAN with DATA_ROOT=landscape)

### Train a GAN on a folder of images

#### Start Training
`
DATA_ROOT=myimages dataset=folder ndf=50 ngf=150 th main.lua
`

You can adjust ndf (number of filters in discriminator's first layer) and ngf (number of filters in generator's first layer) freely, although it's reccomended that the generator has ~2x the filters as the discriminator to prevent the discriminator from beating the generator out, since the generator has a much much harder job.

Keep in mind, you can also pass these arguments when training:
```
batchSize=64              -- Batchsize - didn't get very good results with this over 128...
noise=normal, uniform     -- pass ONE Of these. It seems like normal works a lot better, though.
nz=100                    -- number of dimensions for Z
nThreads=1                -- number of data loading threads
gpu=1                     -- gpu to use
name=experiment1          -- just to make sure you don't overwrite anything cool, change the checkpoint filenames with this
```


#### Resume from checkpoint
`
DATA_ROOT=myimages dataset=folder netD=checkpoints/your_discriminator_net.t7 netG=your_driscriminator_net.t7 th main.lua
`
Passing ndf and ngf will have no effect here - as the networks are loaded from the checkpoints. Resuming from the checkpoint and training on different data can have very interesting effects. Below, a GAN trained on generating landscapes is trained on abstract art for half of an epoch.

![difference](https://raw.githubusercontent.com/robbiebarrat/art-DCGAN/master/images/difference.png)

> **Fork note:** The same experiment from the 2026 landscape network, on the 4,968 abstract paintings in huggan/wikiart. Half an epoch of that set is about 40 updates, and at 40 the change is slight. The flat, saturated look arrives after about 200, by which point the network has been shown about 12,800 paintings. Barrat later put the number he showed his own network at about 400 ([interview, April 2018](https://www.artnome.com/news/2018/3/29/ai-art-just-got-awesome)), so the effect took far more here than he describes. In [issue #16](https://github.com/robbiebarrat/art-DCGAN/issues/16) he advises a few epochs on the second set, which is closer to what it took.
>
> ![Epoch 775, then 40 and 400 updates on abstract paintings, same latent points](images/2026/abstract_shift_panels.png)
>
> [Animation of all 20 steps](https://github.com/tylercope/art-DCGAN-docker/blob/main/results/abstract-shift/abstract_shift.gif), control run and numbers: [art-DCGAN-docker/results/abstract-shift](https://github.com/tylercope/art-DCGAN-docker/tree/main/results/abstract-shift). Generators: [landscape-775-abstract release](https://github.com/tylercope/art-DCGAN/releases/tag/landscape-775-abstract).


#### Generate images with a pre-trained net
`
net=your_generator_net.t7 th generate.lua
`
Very straightforward... I hope. Keep in mind; you can also pass these when generating images:
```
batchSize=36                      -- How many images to generate - keep a multiple of six for unpadded output.
imsize=1                          -- How large the image(s) should be (not in pixels!)
noisemode=normal, line, linefull  -- pass ONE of these. If you pass line, pass batchSize > 1 and imsize = 1, too.
name=generation1                  -- just to make sure you don't overwrite anything cool, change the filename with this
```
####There are more passable arguments on [the unmodified network's page](https://github.com/soumith/dcgan.torch#all-training-options) - I think I included the more important ones here though####



### Coming soon
* Pre-trained networks: flower paintings, cityscapes (comment in the open issue if you have suggestions!)
* creating animated gifs of walks throughout latent space
* a GUI for this whole thing... maybe...
