struct type_6_ {
    member: array<f32>,
}

struct type_10_ {
    member: array<vec4<f32>>,
}

struct type_18_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_19_ {
    member: type_18_,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> sg_lid_1_: u32;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_19_;
@group(0) @binding(1) 
var<storage> l2_taps: type_10_;
@group(0) @binding(2) 
var<storage> l4_taps: type_10_;
@group(0) @binding(3) 
var<storage> readout_params: type_10_;
@group(0) @binding(4) 
var<storage> dry_or_upstream_adj: type_10_;
@group(0) @binding(5) 
var<storage, read_write> primary_out: type_6_;
@group(0) @binding(6) 
var<storage, read_write> l4_adj_out: type_10_;
@group(0) @binding(7) 
var<storage, read_write> weight_grads: type_10_;
var<workgroup> buf_l: array<f32, 320>;
var<workgroup> buf_r: array<f32, 320>;

fn function_() {
    var local: array<f32, 8>;
    var local_1_: array<f32, 16>;
    var local_2_: array<f32, 6>;
    var local_3_: array<f32, 8>;
    var local_4_: array<f32, 16>;
    var local_5_: array<f32, 6>;
    var local_6_: array<f32, 8>;
    var local_7_: array<f32, 16>;
    var local_8_: array<f32, 6>;
    var local_9_: array<f32, 8>;
    var local_10_: array<f32, 16>;
    var local_11_: array<f32, 6>;
    var local_12_: array<f32, 8>;
    var local_13_: array<f32, 16>;
    var local_14_: array<f32, 6>;
    var local_15_: array<f32, 8>;
    var local_16_: array<f32, 16>;
    var local_17_: array<f32, 6>;
    var local_18_: array<vec4<f32>, 3>;
    var local_19_: array<vec4<f32>, 3>;
    var local_20_: array<f32, 8>;
    var local_21_: array<f32, 16>;
    var local_22_: array<f32, 6>;
    var local_23_: array<f32, 8>;
    var local_24_: array<f32, 16>;
    var local_25_: array<f32, 6>;
    var local_26_: array<f32, 8>;
    var local_27_: array<f32, 16>;
    var local_28_: array<f32, 6>;
    var local_29_: array<f32, 8>;
    var local_30_: array<f32, 16>;
    var local_31_: array<f32, 6>;
    var phi_12142_: bool;
    var phi_261_: u32;
    var phi_285_: u32;
    var phi_312_: vec4<f32>;
    var phi_323_: f32;
    var phi_340_: vec4<f32>;
    var phi_351_: f32;
    var phi_352_: f32;
    var phi_363_: bool;
    var phi_379_: bool;
    var phi_386_: type_21_;
    var phi_387_: type_21_;
    var phi_404_: vec4<f32>;
    var phi_415_: f32;
    var phi_432_: vec4<f32>;
    var phi_443_: f32;
    var phi_444_: f32;
    var phi_455_: bool;
    var phi_471_: bool;
    var phi_478_: type_21_;
    var phi_479_: type_21_;
    var phi_480_: bool;
    var phi_484_: type_21_;
    var phi_485_: type_21_;
    var phi_533_: u32;
    var phi_560_: vec4<f32>;
    var phi_571_: f32;
    var phi_588_: vec4<f32>;
    var phi_599_: f32;
    var phi_600_: f32;
    var phi_611_: bool;
    var phi_627_: bool;
    var phi_634_: type_21_;
    var phi_635_: type_21_;
    var phi_652_: vec4<f32>;
    var phi_663_: f32;
    var phi_680_: vec4<f32>;
    var phi_691_: f32;
    var phi_692_: f32;
    var phi_703_: bool;
    var phi_719_: bool;
    var phi_726_: type_21_;
    var phi_727_: type_21_;
    var phi_728_: bool;
    var phi_732_: type_21_;
    var phi_733_: type_21_;
    var phi_738_: type_21_;
    var phi_807_: u32;
    var phi_810_: f32;
    var phi_808_: u32;
    var phi_811_: f32;
    var phi_12192_: bool;
    var local_32_: f32;
    var phi_858_: bool;
    var phi_898_: u32;
    var phi_901_: f32;
    var phi_899_: u32;
    var phi_902_: f32;
    var phi_12189_: bool;
    var local_33_: f32;
    var phi_949_: bool;
    var phi_989_: u32;
    var phi_992_: f32;
    var phi_990_: u32;
    var phi_993_: f32;
    var phi_12132_: bool;
    var local_34_: f32;
    var phi_1040_: bool;
    var phi_1063_: bool;
    var phi_12205_: bool;
    var phi_1069_: f32;
    var phi_12202_: bool;
    var phi_1070_: f32;
    var phi_12199_: bool;
    var phi_1071_: f32;
    var phi_1122_: u32;
    var phi_1125_: f32;
    var phi_1123_: u32;
    var phi_1126_: f32;
    var phi_12213_: bool;
    var local_35_: f32;
    var phi_1173_: bool;
    var phi_1213_: u32;
    var phi_1216_: f32;
    var phi_1214_: u32;
    var phi_1217_: f32;
    var phi_12210_: bool;
    var local_36_: f32;
    var phi_1264_: bool;
    var phi_1304_: u32;
    var phi_1307_: f32;
    var phi_1305_: u32;
    var phi_1308_: f32;
    var phi_12195_: bool;
    var local_37_: f32;
    var phi_1355_: bool;
    var phi_1378_: bool;
    var phi_12229_: bool;
    var phi_1384_: f32;
    var phi_12226_: bool;
    var phi_1385_: f32;
    var phi_12223_: bool;
    var phi_1386_: f32;
    var phi_12221_: bool;
    var phi_12220_: bool;
    var phi_12219_: bool;
    var phi_12218_: bool;
    var phi_12217_: bool;
    var phi_262_: u32;
    var phi_12216_: bool;
    var phi_1479_: vec4<f32>;
    var phi_1480_: vec4<f32>;
    var phi_1492_: bool;
    var phi_1519_: bool;
    var phi_1525_: f32;
    var phi_1564_: vec4<f32>;
    var phi_1565_: vec4<f32>;
    var phi_1566_: vec4<f32>;
    var phi_1578_: bool;
    var phi_1604_: bool;
    var phi_1610_: f32;
    var phi_1666_: u32;
    var phi_1669_: f32;
    var phi_1667_: u32;
    var phi_1670_: f32;
    var phi_12109_: bool;
    var local_38_: f32;
    var phi_1717_: bool;
    var phi_1757_: u32;
    var phi_1760_: f32;
    var phi_1758_: u32;
    var phi_1761_: f32;
    var phi_12106_: bool;
    var local_39_: f32;
    var phi_1808_: bool;
    var phi_1848_: u32;
    var phi_1851_: f32;
    var phi_1849_: u32;
    var phi_1852_: f32;
    var phi_12084_: bool;
    var local_40_: f32;
    var phi_1899_: bool;
    var phi_1922_: bool;
    var phi_12121_: bool;
    var phi_1928_: f32;
    var phi_12118_: bool;
    var phi_1929_: f32;
    var phi_12115_: bool;
    var phi_1930_: f32;
    var phi_1968_: u32;
    var phi_1971_: f32;
    var phi_1969_: u32;
    var phi_1972_: f32;
    var phi_12129_: bool;
    var local_41_: f32;
    var phi_2019_: bool;
    var phi_2059_: u32;
    var phi_2062_: f32;
    var phi_2060_: u32;
    var phi_2063_: f32;
    var phi_12126_: bool;
    var local_42_: f32;
    var phi_2110_: bool;
    var phi_2150_: u32;
    var phi_2153_: f32;
    var phi_2151_: u32;
    var phi_2154_: f32;
    var phi_12112_: bool;
    var local_43_: f32;
    var phi_2201_: bool;
    var phi_2224_: bool;
    var phi_2230_: f32;
    var phi_2231_: f32;
    var phi_2232_: f32;
    var phi_2233_: f32;
    var phi_2425_: u32;
    var phi_2444_: vec4<f32>;
    var phi_2445_: vec4<f32>;
    var phi_2457_: bool;
    var phi_2483_: bool;
    var phi_2489_: f32;
    var phi_2519_: vec4<f32>;
    var phi_2520_: vec4<f32>;
    var phi_2532_: bool;
    var phi_2559_: bool;
    var phi_2565_: f32;
    var phi_2604_: bool;
    var phi_2610_: f32;
    var phi_2641_: bool;
    var phi_2650_: u32;
    var phi_2653_: f32;
    var phi_2651_: u32;
    var phi_2654_: f32;
    var phi_11488_: bool;
    var local_44_: f32;
    var phi_2699_: bool;
    var phi_11500_: bool;
    var phi_2705_: f32;
    var phi_2734_: bool;
    var phi_2743_: u32;
    var phi_2746_: f32;
    var phi_2744_: u32;
    var phi_2747_: f32;
    var phi_11485_: bool;
    var local_45_: f32;
    var phi_2792_: bool;
    var phi_11506_: bool;
    var phi_2798_: f32;
    var phi_2827_: bool;
    var phi_2836_: u32;
    var phi_2839_: f32;
    var phi_2837_: u32;
    var phi_2840_: f32;
    var phi_11464_: bool;
    var local_46_: f32;
    var phi_2885_: bool;
    var phi_11512_: bool;
    var phi_2891_: f32;
    var phi_11511_: bool;
    var phi_2892_: f32;
    var phi_11505_: bool;
    var phi_2893_: f32;
    var phi_11499_: bool;
    var phi_2894_: f32;
    var phi_11495_: bool;
    var phi_2895_: f32;
    var phi_11494_: bool;
    var phi_2896_: f32;
    var phi_2929_: bool;
    var phi_2935_: f32;
    var phi_2966_: bool;
    var phi_2975_: u32;
    var phi_2978_: f32;
    var phi_2976_: u32;
    var phi_2979_: f32;
    var phi_11520_: bool;
    var local_47_: f32;
    var phi_3024_: bool;
    var phi_11534_: bool;
    var phi_3030_: f32;
    var phi_3059_: bool;
    var phi_3068_: u32;
    var phi_3071_: f32;
    var phi_3069_: u32;
    var phi_3072_: f32;
    var phi_11517_: bool;
    var local_48_: f32;
    var phi_3117_: bool;
    var phi_11540_: bool;
    var phi_3123_: f32;
    var phi_3152_: bool;
    var phi_3161_: u32;
    var phi_3164_: f32;
    var phi_3162_: u32;
    var phi_3165_: f32;
    var phi_11491_: bool;
    var local_49_: f32;
    var phi_3210_: bool;
    var phi_11546_: bool;
    var phi_3216_: f32;
    var phi_11545_: bool;
    var phi_3217_: f32;
    var phi_11539_: bool;
    var phi_3218_: f32;
    var phi_11533_: bool;
    var phi_3219_: f32;
    var phi_11529_: bool;
    var phi_3220_: f32;
    var phi_11528_: bool;
    var phi_3221_: f32;
    var phi_11527_: bool;
    var phi_3222_: f32;
    var phi_3263_: bool;
    var phi_3269_: f32;
    var phi_3300_: bool;
    var phi_3309_: u32;
    var phi_3312_: f32;
    var phi_3310_: u32;
    var phi_3313_: f32;
    var phi_11554_: bool;
    var local_50_: f32;
    var phi_3358_: bool;
    var phi_11568_: bool;
    var phi_3364_: f32;
    var phi_3393_: bool;
    var phi_3402_: u32;
    var phi_3405_: f32;
    var phi_3403_: u32;
    var phi_3406_: f32;
    var phi_11551_: bool;
    var local_51_: f32;
    var phi_3451_: bool;
    var phi_11574_: bool;
    var phi_3457_: f32;
    var phi_3486_: bool;
    var phi_3495_: u32;
    var phi_3498_: f32;
    var phi_3496_: u32;
    var phi_3499_: f32;
    var phi_11523_: bool;
    var local_52_: f32;
    var phi_3544_: bool;
    var phi_11580_: bool;
    var phi_3550_: f32;
    var phi_11579_: bool;
    var phi_3551_: f32;
    var phi_11573_: bool;
    var phi_3552_: f32;
    var phi_11567_: bool;
    var phi_3553_: f32;
    var phi_11563_: bool;
    var phi_3554_: f32;
    var phi_11562_: bool;
    var phi_3555_: f32;
    var phi_11561_: bool;
    var phi_3557_: f32;
    var phi_3558_: bool;
    var phi_3601_: bool;
    var phi_3607_: f32;
    var phi_3638_: bool;
    var phi_3647_: u32;
    var phi_3650_: f32;
    var phi_3648_: u32;
    var phi_3651_: f32;
    var phi_11588_: bool;
    var local_53_: f32;
    var phi_3696_: bool;
    var phi_11667_: bool;
    var phi_3702_: f32;
    var phi_3731_: bool;
    var phi_3740_: u32;
    var phi_3743_: f32;
    var phi_3741_: u32;
    var phi_3744_: f32;
    var phi_11585_: bool;
    var local_54_: f32;
    var phi_3789_: bool;
    var phi_11673_: bool;
    var phi_3795_: f32;
    var phi_3824_: bool;
    var phi_3833_: u32;
    var phi_3836_: f32;
    var phi_3834_: u32;
    var phi_3837_: f32;
    var phi_11557_: bool;
    var local_55_: f32;
    var phi_3882_: bool;
    var phi_11679_: bool;
    var phi_3888_: f32;
    var phi_11678_: bool;
    var phi_3889_: f32;
    var phi_11672_: bool;
    var phi_3890_: f32;
    var phi_11666_: bool;
    var phi_3891_: f32;
    var phi_11662_: bool;
    var phi_3892_: f32;
    var phi_11661_: bool;
    var phi_3893_: f32;
    var phi_11660_: bool;
    var phi_3895_: f32;
    var phi_3896_: bool;
    var phi_11659_: bool;
    var phi_3897_: f32;
    var phi_3898_: bool;
    var phi_3915_: vec4<f32>;
    var phi_3928_: vec4<f32>;
    var phi_3941_: vec4<f32>;
    var phi_3957_: vec4<f32>;
    var phi_3970_: vec4<f32>;
    var phi_3983_: vec4<f32>;
    var phi_3996_: vec4<f32>;
    var phi_4009_: vec4<f32>;
    var phi_4022_: vec4<f32>;
    var phi_4038_: vec4<f32>;
    var phi_4051_: vec4<f32>;
    var phi_4064_: vec4<f32>;
    var phi_4077_: vec4<f32>;
    var phi_4089_: bool;
    var phi_4116_: vec4<f32>;
    var phi_4129_: vec4<f32>;
    var phi_4142_: vec4<f32>;
    var phi_4154_: vec4<f32>;
    var phi_4167_: vec4<f32>;
    var phi_4180_: vec4<f32>;
    var phi_4257_: vec4<f32>;
    var phi_4270_: vec4<f32>;
    var phi_4283_: vec4<f32>;
    var phi_4337_: f32;
    var phi_4359_: bool;
    var phi_4375_: bool;
    var phi_4391_: bool;
    var phi_4407_: bool;
    var phi_4443_: bool;
    var phi_4459_: bool;
    var phi_4475_: bool;
    var phi_4491_: bool;
    var phi_4527_: bool;
    var phi_4543_: bool;
    var phi_4559_: bool;
    var phi_4575_: bool;
    var phi_4593_: u32;
    var phi_4627_: bool;
    var phi_4643_: bool;
    var phi_4659_: bool;
    var phi_4675_: bool;
    var phi_4594_: u32;
    var phi_11591_: bool;
    var phi_4742_: vec4<f32>;
    var phi_4755_: vec4<f32>;
    var phi_4768_: vec4<f32>;
    var phi_4781_: vec4<f32>;
    var phi_4794_: vec4<f32>;
    var phi_4807_: vec4<f32>;
    var phi_4885_: vec4<f32>;
    var phi_4898_: vec4<f32>;
    var phi_4911_: vec4<f32>;
    var phi_4965_: f32;
    var phi_4988_: bool;
    var phi_5004_: bool;
    var phi_5020_: bool;
    var phi_5036_: bool;
    var phi_5072_: bool;
    var phi_5088_: bool;
    var phi_5104_: bool;
    var phi_5120_: bool;
    var phi_5156_: bool;
    var phi_5172_: bool;
    var phi_5188_: bool;
    var phi_5204_: bool;
    var phi_5222_: u32;
    var phi_5256_: bool;
    var phi_5272_: bool;
    var phi_5288_: bool;
    var phi_5304_: bool;
    var phi_5223_: u32;
    var phi_11684_: bool;
    var phi_11746_: bool;
    var phi_5357_: f32;
    var phi_5358_: array<vec4<f32>, 3>;
    var phi_5359_: array<vec4<f32>, 3>;
    var phi_11745_: bool;
    var phi_5360_: f32;
    var phi_5361_: array<vec4<f32>, 3>;
    var phi_5362_: array<vec4<f32>, 3>;
    var phi_5363_: array<vec4<f32>, 3>;
    var phi_5364_: array<vec4<f32>, 3>;
    var phi_5385_: bool;
    var phi_5401_: bool;
    var phi_5428_: u32;
    var phi_5429_: u32;
    var phi_11736_: bool;
    var phi_5489_: bool;
    var phi_5507_: bool;
    var phi_5526_: bool;
    var phi_5542_: bool;
    var phi_5569_: u32;
    var phi_5570_: u32;
    var phi_11747_: bool;
    var phi_5630_: bool;
    var phi_5648_: bool;
    var phi_5684_: bool;
    var phi_5700_: bool;
    var phi_5727_: u32;
    var phi_5728_: u32;
    var phi_11760_: bool;
    var phi_5788_: bool;
    var phi_5806_: bool;
    var phi_5825_: bool;
    var phi_5841_: bool;
    var phi_5868_: u32;
    var phi_5869_: u32;
    var phi_11775_: bool;
    var phi_5929_: bool;
    var phi_5947_: bool;
    var phi_5983_: bool;
    var phi_5999_: bool;
    var phi_6026_: u32;
    var phi_6027_: u32;
    var phi_11788_: bool;
    var phi_6087_: bool;
    var phi_6105_: bool;
    var phi_6124_: bool;
    var phi_6140_: bool;
    var phi_6167_: u32;
    var phi_6168_: u32;
    var phi_11803_: bool;
    var phi_6228_: bool;
    var phi_6246_: bool;
    var phi_6282_: bool;
    var phi_6298_: bool;
    var phi_6325_: u32;
    var phi_6326_: u32;
    var phi_11816_: bool;
    var phi_6386_: bool;
    var phi_6404_: bool;
    var phi_6423_: bool;
    var phi_6439_: bool;
    var phi_6466_: u32;
    var phi_6467_: u32;
    var phi_11831_: bool;
    var phi_6527_: bool;
    var phi_6545_: bool;
    var phi_6581_: bool;
    var phi_6597_: bool;
    var phi_6624_: u32;
    var phi_6625_: u32;
    var phi_11844_: bool;
    var phi_6685_: bool;
    var phi_6703_: bool;
    var phi_6722_: bool;
    var phi_6738_: bool;
    var phi_6765_: u32;
    var phi_6766_: u32;
    var phi_11859_: bool;
    var phi_6826_: bool;
    var phi_6844_: bool;
    var phi_6880_: bool;
    var phi_6896_: bool;
    var phi_6923_: u32;
    var phi_6924_: u32;
    var phi_11872_: bool;
    var phi_6984_: bool;
    var phi_7002_: bool;
    var phi_7021_: bool;
    var phi_7037_: bool;
    var phi_7064_: u32;
    var phi_7065_: u32;
    var phi_11887_: bool;
    var phi_7125_: bool;
    var phi_7143_: bool;
    var phi_7182_: bool;
    var phi_7198_: bool;
    var phi_7225_: u32;
    var phi_7226_: u32;
    var phi_11900_: bool;
    var phi_7286_: bool;
    var phi_7304_: bool;
    var phi_7323_: bool;
    var phi_7339_: bool;
    var phi_7366_: u32;
    var phi_7367_: u32;
    var phi_11915_: bool;
    var phi_7427_: bool;
    var phi_7445_: bool;
    var phi_7481_: bool;
    var phi_7497_: bool;
    var phi_7524_: u32;
    var phi_7525_: u32;
    var phi_11928_: bool;
    var phi_7585_: bool;
    var phi_7603_: bool;
    var phi_7622_: bool;
    var phi_7638_: bool;
    var phi_7665_: u32;
    var phi_7666_: u32;
    var phi_11943_: bool;
    var phi_7726_: bool;
    var phi_7744_: bool;
    var phi_7780_: bool;
    var phi_7796_: bool;
    var phi_7823_: u32;
    var phi_7824_: u32;
    var phi_11956_: bool;
    var phi_7884_: bool;
    var phi_7902_: bool;
    var phi_7921_: bool;
    var phi_7937_: bool;
    var phi_7964_: u32;
    var phi_7965_: u32;
    var phi_11971_: bool;
    var phi_8025_: bool;
    var phi_8043_: bool;
    var phi_8079_: bool;
    var phi_8095_: bool;
    var phi_8122_: u32;
    var phi_8123_: u32;
    var phi_11984_: bool;
    var phi_8183_: bool;
    var phi_8201_: bool;
    var phi_8220_: bool;
    var phi_8236_: bool;
    var phi_8263_: u32;
    var phi_8264_: u32;
    var phi_11999_: bool;
    var phi_8324_: bool;
    var phi_8342_: bool;
    var phi_8378_: bool;
    var phi_8394_: bool;
    var phi_8421_: u32;
    var phi_8422_: u32;
    var phi_12012_: bool;
    var phi_8482_: bool;
    var phi_8500_: bool;
    var phi_8519_: bool;
    var phi_8535_: bool;
    var phi_8562_: u32;
    var phi_8563_: u32;
    var phi_12027_: bool;
    var phi_8623_: bool;
    var phi_8641_: bool;
    var phi_8677_: bool;
    var phi_8693_: bool;
    var phi_8720_: u32;
    var phi_8721_: u32;
    var phi_12040_: bool;
    var phi_8781_: bool;
    var phi_8799_: bool;
    var phi_8818_: bool;
    var phi_8834_: bool;
    var phi_8861_: u32;
    var phi_8862_: u32;
    var phi_12055_: bool;
    var phi_8922_: bool;
    var phi_8940_: bool;
    var phi_12077_: bool;
    var phi_8972_: bool;
    var phi_9015_: u32;
    var phi_9016_: u32;
    var phi_12068_: bool;
    var phi_9076_: bool;
    var phi_9150_: u32;
    var phi_9153_: f32;
    var phi_9155_: f32;
    var phi_9178_: vec4<f32>;
    var phi_9190_: bool;
    var phi_9210_: vec4<f32>;
    var phi_9223_: vec4<f32>;
    var phi_9236_: vec4<f32>;
    var phi_9249_: vec4<f32>;
    var phi_9262_: vec4<f32>;
    var phi_9275_: vec4<f32>;
    var phi_9342_: vec4<f32>;
    var phi_9355_: vec4<f32>;
    var phi_9368_: vec4<f32>;
    var phi_9380_: vec4<f32>;
    var phi_9393_: vec4<f32>;
    var phi_9406_: vec4<f32>;
    var phi_9454_: f32;
    var phi_9467_: bool;
    var phi_9489_: vec4<f32>;
    var phi_9502_: vec4<f32>;
    var phi_9515_: vec4<f32>;
    var phi_9528_: vec4<f32>;
    var phi_9541_: vec4<f32>;
    var phi_9554_: vec4<f32>;
    var phi_9622_: vec4<f32>;
    var phi_9635_: vec4<f32>;
    var phi_9648_: vec4<f32>;
    var phi_9661_: vec4<f32>;
    var phi_9674_: vec4<f32>;
    var phi_9687_: vec4<f32>;
    var phi_9735_: f32;
    var phi_9748_: bool;
    var phi_9755_: f32;
    var phi_9151_: u32;
    var phi_9154_: f32;
    var phi_9156_: f32;
    var phi_11343_: bool;
    var local_56_: f32;
    var phi_9767_: bool;
    var local_57_: f32;
    var phi_9783_: bool;
    var phi_11406_: bool;
    var phi_9790_: type_21_;
    var phi_9834_: u32;
    var phi_9837_: f32;
    var phi_9839_: f32;
    var phi_9862_: vec4<f32>;
    var phi_9874_: bool;
    var phi_9894_: vec4<f32>;
    var phi_9907_: vec4<f32>;
    var phi_9920_: vec4<f32>;
    var phi_9933_: vec4<f32>;
    var phi_9946_: vec4<f32>;
    var phi_9959_: vec4<f32>;
    var phi_10026_: vec4<f32>;
    var phi_10039_: vec4<f32>;
    var phi_10052_: vec4<f32>;
    var phi_10064_: vec4<f32>;
    var phi_10077_: vec4<f32>;
    var phi_10090_: vec4<f32>;
    var phi_10138_: f32;
    var phi_10151_: bool;
    var phi_10173_: vec4<f32>;
    var phi_10186_: vec4<f32>;
    var phi_10199_: vec4<f32>;
    var phi_10212_: vec4<f32>;
    var phi_10225_: vec4<f32>;
    var phi_10238_: vec4<f32>;
    var phi_10306_: vec4<f32>;
    var phi_10319_: vec4<f32>;
    var phi_10332_: vec4<f32>;
    var phi_10345_: vec4<f32>;
    var phi_10358_: vec4<f32>;
    var phi_10371_: vec4<f32>;
    var phi_10419_: f32;
    var phi_10432_: bool;
    var phi_10439_: f32;
    var phi_9835_: u32;
    var phi_9838_: f32;
    var phi_9840_: f32;
    var phi_11382_: bool;
    var local_58_: f32;
    var phi_10451_: bool;
    var local_59_: f32;
    var phi_10467_: bool;
    var phi_11433_: bool;
    var phi_10474_: type_21_;
    var phi_11432_: bool;
    var phi_10479_: type_21_;
    var phi_11430_: bool;
    var phi_11429_: bool;
    var phi_10546_: u32;
    var phi_10549_: f32;
    var phi_10547_: u32;
    var phi_10550_: f32;
    var phi_11441_: bool;
    var local_60_: f32;
    var phi_10597_: bool;
    var phi_10637_: u32;
    var phi_10640_: f32;
    var phi_10638_: u32;
    var phi_10641_: f32;
    var phi_11438_: bool;
    var local_61_: f32;
    var phi_10688_: bool;
    var phi_10728_: u32;
    var phi_10731_: f32;
    var phi_10729_: u32;
    var phi_10732_: f32;
    var phi_11426_: bool;
    var local_62_: f32;
    var phi_10779_: bool;
    var phi_10802_: bool;
    var phi_11453_: bool;
    var phi_10808_: f32;
    var phi_11450_: bool;
    var phi_10809_: f32;
    var phi_11447_: bool;
    var phi_10810_: f32;
    var phi_10860_: u32;
    var phi_10863_: f32;
    var phi_10861_: u32;
    var phi_10864_: f32;
    var phi_11461_: bool;
    var local_63_: f32;
    var phi_10911_: bool;
    var phi_10951_: u32;
    var phi_10954_: f32;
    var phi_10952_: u32;
    var phi_10955_: f32;
    var phi_11458_: bool;
    var local_64_: f32;
    var phi_11002_: bool;
    var phi_11042_: u32;
    var phi_11045_: f32;
    var phi_11043_: u32;
    var phi_11046_: f32;
    var phi_11444_: bool;
    var local_65_: f32;
    var phi_11093_: bool;
    var phi_11116_: bool;
    var phi_11122_: f32;
    var phi_11123_: f32;
    var phi_11124_: f32;

    switch bitcast<i32>(0u) {
        default: {
            let _e124_ = wg_id_1_;
            let _e125_ = local_id_1_;
            let _e126_ = sg_lid_1_;
            let _e128_ = arrayLength((&l2_taps.member));
            let _e130_ = arrayLength((&l4_taps.member));
            let _e132_ = arrayLength((&readout_params.member));
            let _e134_ = arrayLength((&dry_or_upstream_adj.member));
            let _e136_ = arrayLength((&primary_out.member));
            let _e138_ = arrayLength((&l4_adj_out.member));
            let _e140_ = arrayLength((&weight_grads.member));
            let _e142_ = (_e125_.x & 255u);
            let _e145_ = uniforms.member.member;
            let _e148_ = uniforms.member.member_1_;
            let _e151_ = uniforms.member.member_2_;
            let _e154_ = uniforms.member.member_3_;
            if (_e145_ == 0u) {
            } else {
                if (_e148_ == 0u) {
                } else {
                    if (_e151_ == 0u) {
                    } else {
                        if (_e154_ == 0u) {
                        } else {
                            let _e161_ = uniforms.member.member_4_;
                            if (_e161_ == 0u) {
                                let _e165_ = uniforms.member.member_7_;
                                let _e168_ = uniforms.member.member_6_;
                                let _e170_ = ((_e168_ & 1u) != 0u);
                                let _e175_ = uniforms.member.member_5_;
                                let _e176_ = (_e175_ == 3u);
                                let _e177_ = select(1u, 2u, _e176_);
                                let _e178_ = (_e175_ != 0u);
                                if (_e124_.z >= _e154_) {
                                } else {
                                    let _e183_ = (_e124_.x * 256u);
                                    if (_e183_ >= _e145_) {
                                    } else {
                                        let _e188_ = (((_e124_.z * select(2u, 1u, _e170_)) * _e165_) * _e148_);
                                        if (_e124_.y < _e151_) {
                                            let _e191_ = ((_e124_.z * _e151_) + _e124_.y);
                                            phi_12142_ = false;
                                            phi_261_ = 0u;
                                            loop {
                                                let _e193_ = phi_12142_;
                                                let _e195_ = phi_261_;
                                                let _e196_ = (_e195_ < 24u);
                                                if _e196_ {
                                                    let _e197_ = (_e183_ + _e142_);
                                                    if (_e197_ >= _e145_) {
                                                        phi_485_ = type_21_(0f, 0f);
                                                    } else {
                                                        let _e199_ = select(6u, 3u, _e170_);
                                                        let _e200_ = (_e195_ < 12u);
                                                        if _e200_ {
                                                            phi_285_ = _e195_;
                                                        } else {
                                                            phi_285_ = (_e195_ - 12u);
                                                        }
                                                        let _e203_ = phi_285_;
                                                        let _e205_ = (_e203_ >> bitcast<u32>(2i));
                                                        let _e206_ = (_e203_ & 3u);
                                                        if _e200_ {
                                                            let _e207_ = (_e197_ < _e177_);
                                                            if _e207_ {
                                                                phi_386_ = type_21_(0f, 0f);
                                                                phi_387_ = type_21_();
                                                            } else {
                                                                let _e211_ = (((_e191_ * _e145_) + (_e197_ - _e177_)) * _e199_);
                                                                let _e212_ = (_e211_ + _e205_);
                                                                let _e213_ = (_e212_ < _e128_);
                                                                if _e213_ {
                                                                    if _e213_ {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    let _e216_ = l2_taps.member[_e212_];
                                                                    phi_312_ = _e216_;
                                                                } else {
                                                                    phi_312_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e218_ = phi_312_;
                                                                let _e219_ = (_e206_ & 3u);
                                                                switch bitcast<i32>(_e219_) {
                                                                    case 0: {
                                                                        phi_323_ = _e218_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_323_ = _e218_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_323_ = _e218_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_323_ = _e218_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e226_ = phi_323_;
                                                                if _e170_ {
                                                                    phi_352_ = 0f;
                                                                } else {
                                                                    let _e228_ = ((_e211_ + 3u) + _e205_);
                                                                    let _e229_ = (_e228_ < _e128_);
                                                                    if _e229_ {
                                                                        if _e229_ {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e232_ = l2_taps.member[_e228_];
                                                                        phi_340_ = _e232_;
                                                                    } else {
                                                                        phi_340_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e234_ = phi_340_;
                                                                    switch bitcast<i32>(_e219_) {
                                                                        case 0: {
                                                                            phi_351_ = _e234_.x;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_351_ = _e234_.y;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_351_ = _e234_.z;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_351_ = _e234_.w;
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e241_ = phi_351_;
                                                                    phi_352_ = _e241_;
                                                                }
                                                                let _e243_ = phi_352_;
                                                                let _e244_ = bitcast<u32>(_e226_);
                                                                let _e245_ = (_e244_ & 2139095040u);
                                                                if (_e245_ == 2139095040u) {
                                                                    phi_363_ = true;
                                                                } else {
                                                                    phi_363_ = (_e245_ == 0u);
                                                                }
                                                                let _e249_ = phi_363_;
                                                                let _e252_ = bitcast<u32>(_e243_);
                                                                let _e253_ = (_e252_ & 2139095040u);
                                                                if (_e253_ == 2139095040u) {
                                                                    phi_379_ = true;
                                                                } else {
                                                                    phi_379_ = (_e253_ == 0u);
                                                                }
                                                                let _e257_ = phi_379_;
                                                                phi_386_ = type_21_();
                                                                phi_387_ = type_21_(bitcast<f32>(select(_e244_, 0u, _e249_)), bitcast<f32>(select(_e252_, 0u, _e257_)));
                                                            }
                                                            let _e262_ = phi_386_;
                                                            let _e264_ = phi_387_;
                                                            phi_478_ = _e262_;
                                                            phi_479_ = _e264_;
                                                            phi_480_ = select(true, false, _e207_);
                                                        } else {
                                                            let _e268_ = (((_e191_ * _e145_) + _e197_) * _e199_);
                                                            let _e269_ = (_e268_ + _e205_);
                                                            let _e270_ = (_e269_ < _e130_);
                                                            if _e270_ {
                                                                if _e270_ {
                                                                } else {
                                                                    phi_12216_ = true;
                                                                    break;
                                                                }
                                                                let _e273_ = l4_taps.member[_e269_];
                                                                phi_404_ = _e273_;
                                                            } else {
                                                                phi_404_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e275_ = phi_404_;
                                                            let _e276_ = (_e206_ & 3u);
                                                            switch bitcast<i32>(_e276_) {
                                                                case 0: {
                                                                    phi_415_ = _e275_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_415_ = _e275_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_415_ = _e275_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_415_ = _e275_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e283_ = phi_415_;
                                                            if _e170_ {
                                                                phi_444_ = 0f;
                                                            } else {
                                                                let _e285_ = ((_e268_ + 3u) + _e205_);
                                                                let _e286_ = (_e285_ < _e130_);
                                                                if _e286_ {
                                                                    if _e286_ {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    let _e289_ = l4_taps.member[_e285_];
                                                                    phi_432_ = _e289_;
                                                                } else {
                                                                    phi_432_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e291_ = phi_432_;
                                                                switch bitcast<i32>(_e276_) {
                                                                    case 0: {
                                                                        phi_443_ = _e291_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_443_ = _e291_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_443_ = _e291_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_443_ = _e291_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e298_ = phi_443_;
                                                                phi_444_ = _e298_;
                                                            }
                                                            let _e300_ = phi_444_;
                                                            let _e301_ = bitcast<u32>(_e283_);
                                                            let _e302_ = (_e301_ & 2139095040u);
                                                            if (_e302_ == 2139095040u) {
                                                                phi_455_ = true;
                                                            } else {
                                                                phi_455_ = (_e302_ == 0u);
                                                            }
                                                            let _e306_ = phi_455_;
                                                            let _e309_ = bitcast<u32>(_e300_);
                                                            let _e310_ = (_e309_ & 2139095040u);
                                                            if (_e310_ == 2139095040u) {
                                                                phi_471_ = true;
                                                            } else {
                                                                phi_471_ = (_e310_ == 0u);
                                                            }
                                                            let _e314_ = phi_471_;
                                                            phi_478_ = type_21_();
                                                            phi_479_ = type_21_(bitcast<f32>(select(_e301_, 0u, _e306_)), bitcast<f32>(select(_e309_, 0u, _e314_)));
                                                            phi_480_ = true;
                                                        }
                                                        let _e319_ = phi_478_;
                                                        let _e321_ = phi_479_;
                                                        let _e323_ = phi_480_;
                                                        if _e323_ {
                                                            phi_484_ = _e321_;
                                                        } else {
                                                            phi_484_ = _e319_;
                                                        }
                                                        let _e325_ = phi_484_;
                                                        phi_485_ = _e325_;
                                                    }
                                                    let _e327_ = phi_485_;
                                                    let _e330_ = (64u + _e142_);
                                                    let _e331_ = (_e330_ < 320u);
                                                    if _e331_ {
                                                    } else {
                                                        phi_12216_ = true;
                                                        break;
                                                    }
                                                    buf_l[_e330_] = _e327_.member;
                                                    if _e170_ {
                                                    } else {
                                                        if _e331_ {
                                                        } else {
                                                            phi_12216_ = true;
                                                            break;
                                                        }
                                                        buf_r[_e330_] = _e327_.member_1_;
                                                    }
                                                    if _e178_ {
                                                        if (_e142_ < 64u) {
                                                            if (_e197_ >= 64u) {
                                                                let _e336_ = (_e197_ - 64u);
                                                                if (_e336_ >= _e145_) {
                                                                    phi_733_ = type_21_(0f, 0f);
                                                                } else {
                                                                    let _e338_ = select(6u, 3u, _e170_);
                                                                    let _e339_ = (_e195_ < 12u);
                                                                    if _e339_ {
                                                                        phi_533_ = _e195_;
                                                                    } else {
                                                                        phi_533_ = (_e195_ - 12u);
                                                                    }
                                                                    let _e342_ = phi_533_;
                                                                    let _e344_ = (_e342_ >> bitcast<u32>(2i));
                                                                    let _e345_ = (_e342_ & 3u);
                                                                    if _e339_ {
                                                                        let _e346_ = (_e336_ < _e177_);
                                                                        if _e346_ {
                                                                            phi_634_ = type_21_(0f, 0f);
                                                                            phi_635_ = type_21_();
                                                                        } else {
                                                                            let _e350_ = (((_e191_ * _e145_) + (_e336_ - _e177_)) * _e338_);
                                                                            let _e351_ = (_e350_ + _e344_);
                                                                            let _e352_ = (_e351_ < _e128_);
                                                                            if _e352_ {
                                                                                if _e352_ {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e355_ = l2_taps.member[_e351_];
                                                                                phi_560_ = _e355_;
                                                                            } else {
                                                                                phi_560_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e357_ = phi_560_;
                                                                            let _e358_ = (_e345_ & 3u);
                                                                            switch bitcast<i32>(_e358_) {
                                                                                case 0: {
                                                                                    phi_571_ = _e357_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_571_ = _e357_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_571_ = _e357_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_571_ = _e357_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e365_ = phi_571_;
                                                                            if _e170_ {
                                                                                phi_600_ = 0f;
                                                                            } else {
                                                                                let _e367_ = ((_e350_ + 3u) + _e344_);
                                                                                let _e368_ = (_e367_ < _e128_);
                                                                                if _e368_ {
                                                                                    if _e368_ {
                                                                                    } else {
                                                                                        phi_12216_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e371_ = l2_taps.member[_e367_];
                                                                                    phi_588_ = _e371_;
                                                                                } else {
                                                                                    phi_588_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e373_ = phi_588_;
                                                                                switch bitcast<i32>(_e358_) {
                                                                                    case 0: {
                                                                                        phi_599_ = _e373_.x;
                                                                                        break;
                                                                                    }
                                                                                    case 1: {
                                                                                        phi_599_ = _e373_.y;
                                                                                        break;
                                                                                    }
                                                                                    case 2: {
                                                                                        phi_599_ = _e373_.z;
                                                                                        break;
                                                                                    }
                                                                                    default: {
                                                                                        phi_599_ = _e373_.w;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e380_ = phi_599_;
                                                                                phi_600_ = _e380_;
                                                                            }
                                                                            let _e382_ = phi_600_;
                                                                            let _e383_ = bitcast<u32>(_e365_);
                                                                            let _e384_ = (_e383_ & 2139095040u);
                                                                            if (_e384_ == 2139095040u) {
                                                                                phi_611_ = true;
                                                                            } else {
                                                                                phi_611_ = (_e384_ == 0u);
                                                                            }
                                                                            let _e388_ = phi_611_;
                                                                            let _e391_ = bitcast<u32>(_e382_);
                                                                            let _e392_ = (_e391_ & 2139095040u);
                                                                            if (_e392_ == 2139095040u) {
                                                                                phi_627_ = true;
                                                                            } else {
                                                                                phi_627_ = (_e392_ == 0u);
                                                                            }
                                                                            let _e396_ = phi_627_;
                                                                            phi_634_ = type_21_();
                                                                            phi_635_ = type_21_(bitcast<f32>(select(_e383_, 0u, _e388_)), bitcast<f32>(select(_e391_, 0u, _e396_)));
                                                                        }
                                                                        let _e401_ = phi_634_;
                                                                        let _e403_ = phi_635_;
                                                                        phi_726_ = _e401_;
                                                                        phi_727_ = _e403_;
                                                                        phi_728_ = select(true, false, _e346_);
                                                                    } else {
                                                                        let _e407_ = (((_e191_ * _e145_) + _e336_) * _e338_);
                                                                        let _e408_ = (_e407_ + _e344_);
                                                                        let _e409_ = (_e408_ < _e130_);
                                                                        if _e409_ {
                                                                            if _e409_ {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e412_ = l4_taps.member[_e408_];
                                                                            phi_652_ = _e412_;
                                                                        } else {
                                                                            phi_652_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e414_ = phi_652_;
                                                                        let _e415_ = (_e345_ & 3u);
                                                                        switch bitcast<i32>(_e415_) {
                                                                            case 0: {
                                                                                phi_663_ = _e414_.x;
                                                                                break;
                                                                            }
                                                                            case 1: {
                                                                                phi_663_ = _e414_.y;
                                                                                break;
                                                                            }
                                                                            case 2: {
                                                                                phi_663_ = _e414_.z;
                                                                                break;
                                                                            }
                                                                            default: {
                                                                                phi_663_ = _e414_.w;
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e422_ = phi_663_;
                                                                        if _e170_ {
                                                                            phi_692_ = 0f;
                                                                        } else {
                                                                            let _e424_ = ((_e407_ + 3u) + _e344_);
                                                                            let _e425_ = (_e424_ < _e130_);
                                                                            if _e425_ {
                                                                                if _e425_ {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e428_ = l4_taps.member[_e424_];
                                                                                phi_680_ = _e428_;
                                                                            } else {
                                                                                phi_680_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e430_ = phi_680_;
                                                                            switch bitcast<i32>(_e415_) {
                                                                                case 0: {
                                                                                    phi_691_ = _e430_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_691_ = _e430_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_691_ = _e430_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_691_ = _e430_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e437_ = phi_691_;
                                                                            phi_692_ = _e437_;
                                                                        }
                                                                        let _e439_ = phi_692_;
                                                                        let _e440_ = bitcast<u32>(_e422_);
                                                                        let _e441_ = (_e440_ & 2139095040u);
                                                                        if (_e441_ == 2139095040u) {
                                                                            phi_703_ = true;
                                                                        } else {
                                                                            phi_703_ = (_e441_ == 0u);
                                                                        }
                                                                        let _e445_ = phi_703_;
                                                                        let _e448_ = bitcast<u32>(_e439_);
                                                                        let _e449_ = (_e448_ & 2139095040u);
                                                                        if (_e449_ == 2139095040u) {
                                                                            phi_719_ = true;
                                                                        } else {
                                                                            phi_719_ = (_e449_ == 0u);
                                                                        }
                                                                        let _e453_ = phi_719_;
                                                                        phi_726_ = type_21_();
                                                                        phi_727_ = type_21_(bitcast<f32>(select(_e440_, 0u, _e445_)), bitcast<f32>(select(_e448_, 0u, _e453_)));
                                                                        phi_728_ = true;
                                                                    }
                                                                    let _e458_ = phi_726_;
                                                                    let _e460_ = phi_727_;
                                                                    let _e462_ = phi_728_;
                                                                    if _e462_ {
                                                                        phi_732_ = _e460_;
                                                                    } else {
                                                                        phi_732_ = _e458_;
                                                                    }
                                                                    let _e464_ = phi_732_;
                                                                    phi_733_ = _e464_;
                                                                }
                                                                let _e466_ = phi_733_;
                                                                phi_738_ = _e466_;
                                                            } else {
                                                                phi_738_ = type_21_(0f, 0f);
                                                            }
                                                            let _e468_ = phi_738_;
                                                            let _e471_ = (_e142_ < 320u);
                                                            if _e471_ {
                                                            } else {
                                                                phi_12216_ = true;
                                                                break;
                                                            }
                                                            buf_l[_e142_] = _e468_.member;
                                                            if _e170_ {
                                                            } else {
                                                                if _e471_ {
                                                                } else {
                                                                    phi_12216_ = true;
                                                                    break;
                                                                }
                                                                buf_r[_e142_] = _e468_.member_1_;
                                                            }
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    let _e475_ = ((_e124_.y * 24u) + _e195_);
                                                    if _e178_ {
                                                        if (_e142_ < 128u) {
                                                            let _e479_ = ((_e183_ >> bitcast<u32>(1i)) + _e142_);
                                                            if (_e479_ < _e148_) {
                                                                let _e482_ = (_e142_ << bitcast<u32>(1i));
                                                                let _e483_ = (64u + _e482_);
                                                                let _e484_ = (_e175_ == 1u);
                                                                if _e484_ {
                                                                    local_29_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e485_ = (_e482_ + 49u);
                                                                    if (_e485_ < 320u) {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    let _e488_ = buf_l[_e485_];
                                                                    let _e491_ = local_29_[0];
                                                                    if (_e483_ < 320u) {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    let _e494_ = buf_l[_e483_];
                                                                    let _e495_ = (_e482_ + 34u);
                                                                    if (_e495_ < 320u) {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    let _e498_ = buf_l[_e495_];
                                                                    phi_807_ = 1u;
                                                                    phi_810_ = ((0.5f * _e488_) + (_e491_ * (_e494_ + _e498_)));
                                                                    loop {
                                                                        let _e503_ = phi_807_;
                                                                        let _e505_ = phi_810_;
                                                                        local_32_ = _e505_;
                                                                        let _e506_ = (_e503_ < 8u);
                                                                        if _e506_ {
                                                                            if _e506_ {
                                                                            } else {
                                                                                phi_12192_ = true;
                                                                                break;
                                                                            }
                                                                            let _e508_ = local_29_[_e503_];
                                                                            let _e509_ = (2u * _e503_);
                                                                            let _e510_ = (_e483_ - _e509_);
                                                                            if (_e510_ < 320u) {
                                                                            } else {
                                                                                phi_12192_ = true;
                                                                                break;
                                                                            }
                                                                            let _e513_ = buf_l[_e510_];
                                                                            let _e515_ = (_e483_ - (30u - _e509_));
                                                                            if (_e515_ < 320u) {
                                                                            } else {
                                                                                phi_12192_ = true;
                                                                                break;
                                                                            }
                                                                            let _e518_ = buf_l[_e515_];
                                                                            phi_808_ = (_e503_ + 1u);
                                                                            phi_811_ = (_e505_ + (_e508_ * (_e513_ + _e518_)));
                                                                        } else {
                                                                            phi_808_ = u32();
                                                                            phi_811_ = f32();
                                                                        }
                                                                        let _e524_ = phi_808_;
                                                                        let _e526_ = phi_811_;
                                                                        phi_807_ = _e524_;
                                                                        phi_810_ = _e526_;
                                                                        phi_12192_ = _e193_;
                                                                        if !(_e506_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e529_ = phi_12192_;
                                                                    phi_12216_ = _e529_;
                                                                    if _e529_ {
                                                                        break;
                                                                    }
                                                                    let _e531_ = local_32_;
                                                                    let _e532_ = bitcast<u32>(_e531_);
                                                                    let _e533_ = (_e532_ & 2139095040u);
                                                                    if (_e533_ == 2139095040u) {
                                                                        phi_858_ = true;
                                                                    } else {
                                                                        phi_858_ = (_e533_ == 0u);
                                                                    }
                                                                    let _e537_ = phi_858_;
                                                                    phi_12199_ = _e529_;
                                                                    phi_1071_ = bitcast<f32>(select(_e532_, 0u, _e537_));
                                                                } else {
                                                                    if (_e175_ == 2u) {
                                                                        local_30_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e541_ = (_e482_ + 33u);
                                                                        if (_e541_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e544_ = buf_l[_e541_];
                                                                        let _e547_ = local_30_[0];
                                                                        if (_e483_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e550_ = buf_l[_e483_];
                                                                        let _e551_ = (_e482_ + 2u);
                                                                        if (_e551_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e554_ = buf_l[_e551_];
                                                                        phi_898_ = 1u;
                                                                        phi_901_ = ((0.5f * _e544_) + (_e547_ * (_e550_ + _e554_)));
                                                                        loop {
                                                                            let _e559_ = phi_898_;
                                                                            let _e561_ = phi_901_;
                                                                            local_33_ = _e561_;
                                                                            let _e562_ = (_e559_ < 16u);
                                                                            if _e562_ {
                                                                                if _e562_ {
                                                                                } else {
                                                                                    phi_12189_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e564_ = local_30_[_e559_];
                                                                                let _e565_ = (2u * _e559_);
                                                                                let _e566_ = (_e483_ - _e565_);
                                                                                if (_e566_ < 320u) {
                                                                                } else {
                                                                                    phi_12189_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e569_ = buf_l[_e566_];
                                                                                let _e571_ = (_e483_ - (62u - _e565_));
                                                                                if (_e571_ < 320u) {
                                                                                } else {
                                                                                    phi_12189_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e574_ = buf_l[_e571_];
                                                                                phi_899_ = (_e559_ + 1u);
                                                                                phi_902_ = (_e561_ + (_e564_ * (_e569_ + _e574_)));
                                                                            } else {
                                                                                phi_899_ = u32();
                                                                                phi_902_ = f32();
                                                                            }
                                                                            let _e580_ = phi_899_;
                                                                            let _e582_ = phi_902_;
                                                                            phi_898_ = _e580_;
                                                                            phi_901_ = _e582_;
                                                                            phi_12189_ = _e193_;
                                                                            if !(_e562_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e585_ = phi_12189_;
                                                                        phi_12216_ = _e585_;
                                                                        if _e585_ {
                                                                            break;
                                                                        }
                                                                        let _e587_ = local_33_;
                                                                        let _e588_ = bitcast<u32>(_e587_);
                                                                        let _e589_ = (_e588_ & 2139095040u);
                                                                        if (_e589_ == 2139095040u) {
                                                                            phi_949_ = true;
                                                                        } else {
                                                                            phi_949_ = (_e589_ == 0u);
                                                                        }
                                                                        let _e593_ = phi_949_;
                                                                        phi_12202_ = _e585_;
                                                                        phi_1070_ = bitcast<f32>(select(_e588_, 0u, _e593_));
                                                                    } else {
                                                                        if _e176_ {
                                                                            local_31_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e596_ = (_e482_ + 53u);
                                                                            if (_e596_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e599_ = buf_l[_e596_];
                                                                            let _e602_ = local_31_[0];
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e605_ = buf_l[_e483_];
                                                                            let _e606_ = (_e482_ + 42u);
                                                                            if (_e606_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e609_ = buf_l[_e606_];
                                                                            phi_989_ = 1u;
                                                                            phi_992_ = ((0.5f * _e599_) + (_e602_ * (_e605_ + _e609_)));
                                                                            loop {
                                                                                let _e614_ = phi_989_;
                                                                                let _e616_ = phi_992_;
                                                                                local_34_ = _e616_;
                                                                                let _e617_ = (_e614_ < 6u);
                                                                                if _e617_ {
                                                                                    if _e617_ {
                                                                                    } else {
                                                                                        phi_12132_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e619_ = local_31_[_e614_];
                                                                                    let _e620_ = (2u * _e614_);
                                                                                    let _e621_ = (_e483_ - _e620_);
                                                                                    if (_e621_ < 320u) {
                                                                                    } else {
                                                                                        phi_12132_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e624_ = buf_l[_e621_];
                                                                                    let _e626_ = (_e483_ - (22u - _e620_));
                                                                                    if (_e626_ < 320u) {
                                                                                    } else {
                                                                                        phi_12132_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e629_ = buf_l[_e626_];
                                                                                    phi_990_ = (_e614_ + 1u);
                                                                                    phi_993_ = (_e616_ + (_e619_ * (_e624_ + _e629_)));
                                                                                } else {
                                                                                    phi_990_ = u32();
                                                                                    phi_993_ = f32();
                                                                                }
                                                                                let _e635_ = phi_990_;
                                                                                let _e637_ = phi_993_;
                                                                                phi_989_ = _e635_;
                                                                                phi_992_ = _e637_;
                                                                                phi_12132_ = _e193_;
                                                                                if !(_e617_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e640_ = phi_12132_;
                                                                            phi_12216_ = _e640_;
                                                                            if _e640_ {
                                                                                break;
                                                                            }
                                                                            let _e642_ = local_34_;
                                                                            let _e643_ = bitcast<u32>(_e642_);
                                                                            let _e644_ = (_e643_ & 2139095040u);
                                                                            if (_e644_ == 2139095040u) {
                                                                                phi_1040_ = true;
                                                                            } else {
                                                                                phi_1040_ = (_e644_ == 0u);
                                                                            }
                                                                            let _e648_ = phi_1040_;
                                                                            phi_12205_ = _e640_;
                                                                            phi_1069_ = bitcast<f32>(select(_e643_, 0u, _e648_));
                                                                        } else {
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e653_ = buf_l[_e483_];
                                                                            let _e654_ = bitcast<u32>(_e653_);
                                                                            let _e655_ = (_e654_ & 2139095040u);
                                                                            if (_e655_ == 2139095040u) {
                                                                                phi_1063_ = true;
                                                                            } else {
                                                                                phi_1063_ = (_e655_ == 0u);
                                                                            }
                                                                            let _e659_ = phi_1063_;
                                                                            phi_12205_ = _e193_;
                                                                            phi_1069_ = bitcast<f32>(select(_e654_, 0u, _e659_));
                                                                        }
                                                                        let _e663_ = phi_12205_;
                                                                        let _e665_ = phi_1069_;
                                                                        phi_12202_ = _e663_;
                                                                        phi_1070_ = _e665_;
                                                                    }
                                                                    let _e667_ = phi_12202_;
                                                                    let _e669_ = phi_1070_;
                                                                    phi_12199_ = _e667_;
                                                                    phi_1071_ = _e669_;
                                                                }
                                                                let _e671_ = phi_12199_;
                                                                let _e673_ = phi_1071_;
                                                                let _e676_ = ((_e188_ + (_e475_ * _e148_)) + _e479_);
                                                                let _e677_ = (_e676_ < _e136_);
                                                                if _e677_ {
                                                                    if _e677_ {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e676_] = _e673_;
                                                                }
                                                                if _e170_ {
                                                                    phi_12221_ = _e671_;
                                                                } else {
                                                                    if _e484_ {
                                                                        local_26_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e680_ = (_e482_ + 49u);
                                                                        if (_e680_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e683_ = buf_r[_e680_];
                                                                        let _e686_ = local_26_[0];
                                                                        if (_e483_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e689_ = buf_r[_e483_];
                                                                        let _e690_ = (_e482_ + 34u);
                                                                        if (_e690_ < 320u) {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        let _e693_ = buf_r[_e690_];
                                                                        phi_1122_ = 1u;
                                                                        phi_1125_ = ((0.5f * _e683_) + (_e686_ * (_e689_ + _e693_)));
                                                                        loop {
                                                                            let _e698_ = phi_1122_;
                                                                            let _e700_ = phi_1125_;
                                                                            local_35_ = _e700_;
                                                                            let _e701_ = (_e698_ < 8u);
                                                                            if _e701_ {
                                                                                if _e701_ {
                                                                                } else {
                                                                                    phi_12213_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e703_ = local_26_[_e698_];
                                                                                let _e704_ = (2u * _e698_);
                                                                                let _e705_ = (_e483_ - _e704_);
                                                                                if (_e705_ < 320u) {
                                                                                } else {
                                                                                    phi_12213_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e708_ = buf_r[_e705_];
                                                                                let _e710_ = (_e483_ - (30u - _e704_));
                                                                                if (_e710_ < 320u) {
                                                                                } else {
                                                                                    phi_12213_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e713_ = buf_r[_e710_];
                                                                                phi_1123_ = (_e698_ + 1u);
                                                                                phi_1126_ = (_e700_ + (_e703_ * (_e708_ + _e713_)));
                                                                            } else {
                                                                                phi_1123_ = u32();
                                                                                phi_1126_ = f32();
                                                                            }
                                                                            let _e719_ = phi_1123_;
                                                                            let _e721_ = phi_1126_;
                                                                            phi_1122_ = _e719_;
                                                                            phi_1125_ = _e721_;
                                                                            phi_12213_ = _e671_;
                                                                            if !(_e701_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e724_ = phi_12213_;
                                                                        phi_12216_ = _e724_;
                                                                        if _e724_ {
                                                                            break;
                                                                        }
                                                                        let _e726_ = local_35_;
                                                                        let _e727_ = bitcast<u32>(_e726_);
                                                                        let _e728_ = (_e727_ & 2139095040u);
                                                                        if (_e728_ == 2139095040u) {
                                                                            phi_1173_ = true;
                                                                        } else {
                                                                            phi_1173_ = (_e728_ == 0u);
                                                                        }
                                                                        let _e732_ = phi_1173_;
                                                                        phi_12223_ = _e724_;
                                                                        phi_1386_ = bitcast<f32>(select(_e727_, 0u, _e732_));
                                                                    } else {
                                                                        if (_e175_ == 2u) {
                                                                            local_27_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e736_ = (_e482_ + 33u);
                                                                            if (_e736_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e739_ = buf_r[_e736_];
                                                                            let _e742_ = local_27_[0];
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e745_ = buf_r[_e483_];
                                                                            let _e746_ = (_e482_ + 2u);
                                                                            if (_e746_ < 320u) {
                                                                            } else {
                                                                                phi_12216_ = true;
                                                                                break;
                                                                            }
                                                                            let _e749_ = buf_r[_e746_];
                                                                            phi_1213_ = 1u;
                                                                            phi_1216_ = ((0.5f * _e739_) + (_e742_ * (_e745_ + _e749_)));
                                                                            loop {
                                                                                let _e754_ = phi_1213_;
                                                                                let _e756_ = phi_1216_;
                                                                                local_36_ = _e756_;
                                                                                let _e757_ = (_e754_ < 16u);
                                                                                if _e757_ {
                                                                                    if _e757_ {
                                                                                    } else {
                                                                                        phi_12210_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e759_ = local_27_[_e754_];
                                                                                    let _e760_ = (2u * _e754_);
                                                                                    let _e761_ = (_e483_ - _e760_);
                                                                                    if (_e761_ < 320u) {
                                                                                    } else {
                                                                                        phi_12210_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e764_ = buf_r[_e761_];
                                                                                    let _e766_ = (_e483_ - (62u - _e760_));
                                                                                    if (_e766_ < 320u) {
                                                                                    } else {
                                                                                        phi_12210_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e769_ = buf_r[_e766_];
                                                                                    phi_1214_ = (_e754_ + 1u);
                                                                                    phi_1217_ = (_e756_ + (_e759_ * (_e764_ + _e769_)));
                                                                                } else {
                                                                                    phi_1214_ = u32();
                                                                                    phi_1217_ = f32();
                                                                                }
                                                                                let _e775_ = phi_1214_;
                                                                                let _e777_ = phi_1217_;
                                                                                phi_1213_ = _e775_;
                                                                                phi_1216_ = _e777_;
                                                                                phi_12210_ = _e671_;
                                                                                if !(_e757_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e780_ = phi_12210_;
                                                                            phi_12216_ = _e780_;
                                                                            if _e780_ {
                                                                                break;
                                                                            }
                                                                            let _e782_ = local_36_;
                                                                            let _e783_ = bitcast<u32>(_e782_);
                                                                            let _e784_ = (_e783_ & 2139095040u);
                                                                            if (_e784_ == 2139095040u) {
                                                                                phi_1264_ = true;
                                                                            } else {
                                                                                phi_1264_ = (_e784_ == 0u);
                                                                            }
                                                                            let _e788_ = phi_1264_;
                                                                            phi_12226_ = _e780_;
                                                                            phi_1385_ = bitcast<f32>(select(_e783_, 0u, _e788_));
                                                                        } else {
                                                                            if _e176_ {
                                                                                local_28_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e791_ = (_e482_ + 53u);
                                                                                if (_e791_ < 320u) {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e794_ = buf_r[_e791_];
                                                                                let _e797_ = local_28_[0];
                                                                                if (_e483_ < 320u) {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e800_ = buf_r[_e483_];
                                                                                let _e801_ = (_e482_ + 42u);
                                                                                if (_e801_ < 320u) {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e804_ = buf_r[_e801_];
                                                                                phi_1304_ = 1u;
                                                                                phi_1307_ = ((0.5f * _e794_) + (_e797_ * (_e800_ + _e804_)));
                                                                                loop {
                                                                                    let _e809_ = phi_1304_;
                                                                                    let _e811_ = phi_1307_;
                                                                                    local_37_ = _e811_;
                                                                                    let _e812_ = (_e809_ < 6u);
                                                                                    if _e812_ {
                                                                                        if _e812_ {
                                                                                        } else {
                                                                                            phi_12195_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e814_ = local_28_[_e809_];
                                                                                        let _e815_ = (2u * _e809_);
                                                                                        let _e816_ = (_e483_ - _e815_);
                                                                                        if (_e816_ < 320u) {
                                                                                        } else {
                                                                                            phi_12195_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e819_ = buf_r[_e816_];
                                                                                        let _e821_ = (_e483_ - (22u - _e815_));
                                                                                        if (_e821_ < 320u) {
                                                                                        } else {
                                                                                            phi_12195_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e824_ = buf_r[_e821_];
                                                                                        phi_1305_ = (_e809_ + 1u);
                                                                                        phi_1308_ = (_e811_ + (_e814_ * (_e819_ + _e824_)));
                                                                                    } else {
                                                                                        phi_1305_ = u32();
                                                                                        phi_1308_ = f32();
                                                                                    }
                                                                                    let _e830_ = phi_1305_;
                                                                                    let _e832_ = phi_1308_;
                                                                                    phi_1304_ = _e830_;
                                                                                    phi_1307_ = _e832_;
                                                                                    phi_12195_ = _e671_;
                                                                                    if !(_e812_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e835_ = phi_12195_;
                                                                                phi_12216_ = _e835_;
                                                                                if _e835_ {
                                                                                    break;
                                                                                }
                                                                                let _e837_ = local_37_;
                                                                                let _e838_ = bitcast<u32>(_e837_);
                                                                                let _e839_ = (_e838_ & 2139095040u);
                                                                                if (_e839_ == 2139095040u) {
                                                                                    phi_1355_ = true;
                                                                                } else {
                                                                                    phi_1355_ = (_e839_ == 0u);
                                                                                }
                                                                                let _e843_ = phi_1355_;
                                                                                phi_12229_ = _e835_;
                                                                                phi_1384_ = bitcast<f32>(select(_e838_, 0u, _e843_));
                                                                            } else {
                                                                                if (_e483_ < 320u) {
                                                                                } else {
                                                                                    phi_12216_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e848_ = buf_r[_e483_];
                                                                                let _e849_ = bitcast<u32>(_e848_);
                                                                                let _e850_ = (_e849_ & 2139095040u);
                                                                                if (_e850_ == 2139095040u) {
                                                                                    phi_1378_ = true;
                                                                                } else {
                                                                                    phi_1378_ = (_e850_ == 0u);
                                                                                }
                                                                                let _e854_ = phi_1378_;
                                                                                phi_12229_ = _e671_;
                                                                                phi_1384_ = bitcast<f32>(select(_e849_, 0u, _e854_));
                                                                            }
                                                                            let _e858_ = phi_12229_;
                                                                            let _e860_ = phi_1384_;
                                                                            phi_12226_ = _e858_;
                                                                            phi_1385_ = _e860_;
                                                                        }
                                                                        let _e862_ = phi_12226_;
                                                                        let _e864_ = phi_1385_;
                                                                        phi_12223_ = _e862_;
                                                                        phi_1386_ = _e864_;
                                                                    }
                                                                    let _e866_ = phi_12223_;
                                                                    let _e868_ = phi_1386_;
                                                                    let _e872_ = ((_e188_ + ((_e165_ + _e475_) * _e148_)) + _e479_);
                                                                    let _e873_ = (_e872_ < _e136_);
                                                                    if _e873_ {
                                                                        if _e873_ {
                                                                        } else {
                                                                            phi_12216_ = true;
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e872_] = _e868_;
                                                                    }
                                                                    phi_12221_ = _e866_;
                                                                }
                                                                let _e877_ = phi_12221_;
                                                                phi_12220_ = _e877_;
                                                            } else {
                                                                phi_12220_ = _e193_;
                                                            }
                                                            let _e879_ = phi_12220_;
                                                            phi_12219_ = _e879_;
                                                        } else {
                                                            phi_12219_ = _e193_;
                                                        }
                                                        let _e881_ = phi_12219_;
                                                        phi_12218_ = _e881_;
                                                    } else {
                                                        if (_e197_ < _e148_) {
                                                            let _e885_ = ((_e188_ + (_e475_ * _e148_)) + _e197_);
                                                            if _e331_ {
                                                            } else {
                                                                phi_12216_ = true;
                                                                break;
                                                            }
                                                            let _e886_ = buf_l[_e330_];
                                                            let _e887_ = (_e885_ < _e136_);
                                                            if _e887_ {
                                                                if _e887_ {
                                                                } else {
                                                                    phi_12216_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e885_] = _e886_;
                                                            }
                                                            if _e170_ {
                                                            } else {
                                                                let _e893_ = ((_e188_ + ((_e165_ + _e475_) * _e148_)) + _e197_);
                                                                if _e331_ {
                                                                } else {
                                                                    phi_12216_ = true;
                                                                    break;
                                                                }
                                                                let _e895_ = buf_r[_e330_];
                                                                let _e896_ = (_e893_ < _e136_);
                                                                if _e896_ {
                                                                    if _e896_ {
                                                                    } else {
                                                                        phi_12216_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e893_] = _e895_;
                                                                }
                                                            }
                                                        }
                                                        phi_12218_ = _e193_;
                                                    }
                                                    let _e900_ = phi_12218_;
                                                    workgroupBarrier();
                                                    phi_12217_ = _e900_;
                                                    phi_262_ = (_e195_ + 1u);
                                                } else {
                                                    phi_12217_ = _e193_;
                                                    phi_262_ = u32();
                                                }
                                                let _e903_ = phi_12217_;
                                                let _e905_ = phi_262_;
                                                phi_12142_ = _e903_;
                                                phi_261_ = _e905_;
                                                phi_12216_ = _e903_;
                                                if !(_e196_) {
                                                    break;
                                                }
                                            }
                                            let _e908_ = phi_12216_;
                                            if _e908_ {
                                                break;
                                            }
                                        } else {
                                            if ((_e168_ & 2u) != 0u) {
                                                if (_e124_.y == _e151_) {
                                                    let _e910_ = (_e151_ * 24u);
                                                    let _e911_ = (_e183_ + _e142_);
                                                    if (_e911_ < _e145_) {
                                                        let _e914_ = ((_e124_.z * _e145_) + _e911_);
                                                        let _e915_ = (_e914_ < _e134_);
                                                        if _e915_ {
                                                            if _e915_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e918_ = dry_or_upstream_adj.member[_e914_];
                                                            phi_1479_ = _e918_;
                                                        } else {
                                                            phi_1479_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e920_ = phi_1479_;
                                                        phi_1480_ = _e920_;
                                                    } else {
                                                        phi_1480_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e922_ = phi_1480_;
                                                    let _e924_ = bitcast<u32>(_e922_.x);
                                                    let _e925_ = (_e924_ & 2139095040u);
                                                    if (_e925_ == 2139095040u) {
                                                        phi_1492_ = true;
                                                    } else {
                                                        phi_1492_ = (_e925_ == 0u);
                                                    }
                                                    let _e929_ = phi_1492_;
                                                    let _e932_ = (64u + _e142_);
                                                    let _e933_ = (_e932_ < 320u);
                                                    if _e933_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e932_] = bitcast<f32>(select(_e924_, 0u, _e929_));
                                                    if _e170_ {
                                                        phi_1525_ = 0f;
                                                    } else {
                                                        let _e936_ = bitcast<u32>(_e922_.y);
                                                        let _e937_ = (_e936_ & 2139095040u);
                                                        if (_e937_ == 2139095040u) {
                                                            phi_1519_ = true;
                                                        } else {
                                                            phi_1519_ = (_e937_ == 0u);
                                                        }
                                                        let _e941_ = phi_1519_;
                                                        phi_1525_ = bitcast<f32>(select(_e936_, 0u, _e941_));
                                                    }
                                                    let _e945_ = phi_1525_;
                                                    if _e933_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e932_] = _e945_;
                                                    if _e178_ {
                                                        if (_e142_ < 64u) {
                                                            if (_e911_ >= 64u) {
                                                                let _e949_ = (_e911_ - 64u);
                                                                if (_e949_ < _e145_) {
                                                                    let _e952_ = ((_e124_.z * _e145_) + _e949_);
                                                                    let _e953_ = (_e952_ < _e134_);
                                                                    if _e953_ {
                                                                        if _e953_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e956_ = dry_or_upstream_adj.member[_e952_];
                                                                        phi_1564_ = _e956_;
                                                                    } else {
                                                                        phi_1564_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e958_ = phi_1564_;
                                                                    phi_1565_ = _e958_;
                                                                } else {
                                                                    phi_1565_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e960_ = phi_1565_;
                                                                phi_1566_ = _e960_;
                                                            } else {
                                                                phi_1566_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e962_ = phi_1566_;
                                                            let _e964_ = bitcast<u32>(_e962_.x);
                                                            let _e965_ = (_e964_ & 2139095040u);
                                                            if (_e965_ == 2139095040u) {
                                                                phi_1578_ = true;
                                                            } else {
                                                                phi_1578_ = (_e965_ == 0u);
                                                            }
                                                            let _e969_ = phi_1578_;
                                                            let _e972_ = (_e142_ < 320u);
                                                            if _e972_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_l[_e142_] = bitcast<f32>(select(_e964_, 0u, _e969_));
                                                            if _e170_ {
                                                                phi_1610_ = 0f;
                                                            } else {
                                                                let _e975_ = bitcast<u32>(_e962_.y);
                                                                let _e976_ = (_e975_ & 2139095040u);
                                                                if (_e976_ == 2139095040u) {
                                                                    phi_1604_ = true;
                                                                } else {
                                                                    phi_1604_ = (_e976_ == 0u);
                                                                }
                                                                let _e980_ = phi_1604_;
                                                                phi_1610_ = bitcast<f32>(select(_e975_, 0u, _e980_));
                                                            }
                                                            let _e984_ = phi_1610_;
                                                            if _e972_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e142_] = _e984_;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    if _e178_ {
                                                        if (_e142_ < 128u) {
                                                            let _e989_ = ((_e183_ >> bitcast<u32>(1i)) + _e142_);
                                                            if (_e989_ < _e148_) {
                                                                let _e992_ = (_e142_ << bitcast<u32>(1i));
                                                                let _e993_ = (64u + _e992_);
                                                                let _e994_ = (_e175_ == 1u);
                                                                if _e994_ {
                                                                    local_23_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e995_ = (_e992_ + 49u);
                                                                    if (_e995_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e998_ = buf_l[_e995_];
                                                                    let _e1001_ = local_23_[0];
                                                                    if (_e993_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1004_ = buf_l[_e993_];
                                                                    let _e1005_ = (_e992_ + 34u);
                                                                    if (_e1005_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1008_ = buf_l[_e1005_];
                                                                    phi_1666_ = 1u;
                                                                    phi_1669_ = ((0.5f * _e998_) + (_e1001_ * (_e1004_ + _e1008_)));
                                                                    loop {
                                                                        let _e1013_ = phi_1666_;
                                                                        let _e1015_ = phi_1669_;
                                                                        local_38_ = _e1015_;
                                                                        let _e1016_ = (_e1013_ < 8u);
                                                                        if _e1016_ {
                                                                            if _e1016_ {
                                                                            } else {
                                                                                phi_12109_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1018_ = local_23_[_e1013_];
                                                                            let _e1019_ = (2u * _e1013_);
                                                                            let _e1020_ = (_e993_ - _e1019_);
                                                                            if (_e1020_ < 320u) {
                                                                            } else {
                                                                                phi_12109_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1023_ = buf_l[_e1020_];
                                                                            let _e1025_ = (_e993_ - (30u - _e1019_));
                                                                            if (_e1025_ < 320u) {
                                                                            } else {
                                                                                phi_12109_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1028_ = buf_l[_e1025_];
                                                                            phi_1667_ = (_e1013_ + 1u);
                                                                            phi_1670_ = (_e1015_ + (_e1018_ * (_e1023_ + _e1028_)));
                                                                        } else {
                                                                            phi_1667_ = u32();
                                                                            phi_1670_ = f32();
                                                                        }
                                                                        let _e1034_ = phi_1667_;
                                                                        let _e1036_ = phi_1670_;
                                                                        phi_1666_ = _e1034_;
                                                                        phi_1669_ = _e1036_;
                                                                        phi_12109_ = false;
                                                                        if !(_e1016_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1039_ = phi_12109_;
                                                                    if _e1039_ {
                                                                        break;
                                                                    }
                                                                    let _e1041_ = local_38_;
                                                                    let _e1042_ = bitcast<u32>(_e1041_);
                                                                    let _e1043_ = (_e1042_ & 2139095040u);
                                                                    if (_e1043_ == 2139095040u) {
                                                                        phi_1717_ = true;
                                                                    } else {
                                                                        phi_1717_ = (_e1043_ == 0u);
                                                                    }
                                                                    let _e1047_ = phi_1717_;
                                                                    phi_12115_ = _e1039_;
                                                                    phi_1930_ = bitcast<f32>(select(_e1042_, 0u, _e1047_));
                                                                } else {
                                                                    if (_e175_ == 2u) {
                                                                        local_24_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1051_ = (_e992_ + 33u);
                                                                        if (_e1051_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1054_ = buf_l[_e1051_];
                                                                        let _e1057_ = local_24_[0];
                                                                        if (_e993_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1060_ = buf_l[_e993_];
                                                                        let _e1061_ = (_e992_ + 2u);
                                                                        if (_e1061_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1064_ = buf_l[_e1061_];
                                                                        phi_1757_ = 1u;
                                                                        phi_1760_ = ((0.5f * _e1054_) + (_e1057_ * (_e1060_ + _e1064_)));
                                                                        loop {
                                                                            let _e1069_ = phi_1757_;
                                                                            let _e1071_ = phi_1760_;
                                                                            local_39_ = _e1071_;
                                                                            let _e1072_ = (_e1069_ < 16u);
                                                                            if _e1072_ {
                                                                                if _e1072_ {
                                                                                } else {
                                                                                    phi_12106_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1074_ = local_24_[_e1069_];
                                                                                let _e1075_ = (2u * _e1069_);
                                                                                let _e1076_ = (_e993_ - _e1075_);
                                                                                if (_e1076_ < 320u) {
                                                                                } else {
                                                                                    phi_12106_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1079_ = buf_l[_e1076_];
                                                                                let _e1081_ = (_e993_ - (62u - _e1075_));
                                                                                if (_e1081_ < 320u) {
                                                                                } else {
                                                                                    phi_12106_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1084_ = buf_l[_e1081_];
                                                                                phi_1758_ = (_e1069_ + 1u);
                                                                                phi_1761_ = (_e1071_ + (_e1074_ * (_e1079_ + _e1084_)));
                                                                            } else {
                                                                                phi_1758_ = u32();
                                                                                phi_1761_ = f32();
                                                                            }
                                                                            let _e1090_ = phi_1758_;
                                                                            let _e1092_ = phi_1761_;
                                                                            phi_1757_ = _e1090_;
                                                                            phi_1760_ = _e1092_;
                                                                            phi_12106_ = false;
                                                                            if !(_e1072_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1095_ = phi_12106_;
                                                                        if _e1095_ {
                                                                            break;
                                                                        }
                                                                        let _e1097_ = local_39_;
                                                                        let _e1098_ = bitcast<u32>(_e1097_);
                                                                        let _e1099_ = (_e1098_ & 2139095040u);
                                                                        if (_e1099_ == 2139095040u) {
                                                                            phi_1808_ = true;
                                                                        } else {
                                                                            phi_1808_ = (_e1099_ == 0u);
                                                                        }
                                                                        let _e1103_ = phi_1808_;
                                                                        phi_12118_ = _e1095_;
                                                                        phi_1929_ = bitcast<f32>(select(_e1098_, 0u, _e1103_));
                                                                    } else {
                                                                        if _e176_ {
                                                                            local_25_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1106_ = (_e992_ + 53u);
                                                                            if (_e1106_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1109_ = buf_l[_e1106_];
                                                                            let _e1112_ = local_25_[0];
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1115_ = buf_l[_e993_];
                                                                            let _e1116_ = (_e992_ + 42u);
                                                                            if (_e1116_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1119_ = buf_l[_e1116_];
                                                                            phi_1848_ = 1u;
                                                                            phi_1851_ = ((0.5f * _e1109_) + (_e1112_ * (_e1115_ + _e1119_)));
                                                                            loop {
                                                                                let _e1124_ = phi_1848_;
                                                                                let _e1126_ = phi_1851_;
                                                                                local_40_ = _e1126_;
                                                                                let _e1127_ = (_e1124_ < 6u);
                                                                                if _e1127_ {
                                                                                    if _e1127_ {
                                                                                    } else {
                                                                                        phi_12084_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1129_ = local_25_[_e1124_];
                                                                                    let _e1130_ = (2u * _e1124_);
                                                                                    let _e1131_ = (_e993_ - _e1130_);
                                                                                    if (_e1131_ < 320u) {
                                                                                    } else {
                                                                                        phi_12084_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1134_ = buf_l[_e1131_];
                                                                                    let _e1136_ = (_e993_ - (22u - _e1130_));
                                                                                    if (_e1136_ < 320u) {
                                                                                    } else {
                                                                                        phi_12084_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1139_ = buf_l[_e1136_];
                                                                                    phi_1849_ = (_e1124_ + 1u);
                                                                                    phi_1852_ = (_e1126_ + (_e1129_ * (_e1134_ + _e1139_)));
                                                                                } else {
                                                                                    phi_1849_ = u32();
                                                                                    phi_1852_ = f32();
                                                                                }
                                                                                let _e1145_ = phi_1849_;
                                                                                let _e1147_ = phi_1852_;
                                                                                phi_1848_ = _e1145_;
                                                                                phi_1851_ = _e1147_;
                                                                                phi_12084_ = false;
                                                                                if !(_e1127_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1150_ = phi_12084_;
                                                                            if _e1150_ {
                                                                                break;
                                                                            }
                                                                            let _e1152_ = local_40_;
                                                                            let _e1153_ = bitcast<u32>(_e1152_);
                                                                            let _e1154_ = (_e1153_ & 2139095040u);
                                                                            if (_e1154_ == 2139095040u) {
                                                                                phi_1899_ = true;
                                                                            } else {
                                                                                phi_1899_ = (_e1154_ == 0u);
                                                                            }
                                                                            let _e1158_ = phi_1899_;
                                                                            phi_12121_ = _e1150_;
                                                                            phi_1928_ = bitcast<f32>(select(_e1153_, 0u, _e1158_));
                                                                        } else {
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1163_ = buf_l[_e993_];
                                                                            let _e1164_ = bitcast<u32>(_e1163_);
                                                                            let _e1165_ = (_e1164_ & 2139095040u);
                                                                            if (_e1165_ == 2139095040u) {
                                                                                phi_1922_ = true;
                                                                            } else {
                                                                                phi_1922_ = (_e1165_ == 0u);
                                                                            }
                                                                            let _e1169_ = phi_1922_;
                                                                            phi_12121_ = false;
                                                                            phi_1928_ = bitcast<f32>(select(_e1164_, 0u, _e1169_));
                                                                        }
                                                                        let _e1173_ = phi_12121_;
                                                                        let _e1175_ = phi_1928_;
                                                                        phi_12118_ = _e1173_;
                                                                        phi_1929_ = _e1175_;
                                                                    }
                                                                    let _e1177_ = phi_12118_;
                                                                    let _e1179_ = phi_1929_;
                                                                    phi_12115_ = _e1177_;
                                                                    phi_1930_ = _e1179_;
                                                                }
                                                                let _e1181_ = phi_12115_;
                                                                let _e1183_ = phi_1930_;
                                                                if _e170_ {
                                                                    phi_2233_ = 0f;
                                                                } else {
                                                                    if _e994_ {
                                                                        local_20_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e1184_ = (_e992_ + 49u);
                                                                        if (_e1184_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1187_ = buf_r[_e1184_];
                                                                        let _e1190_ = local_20_[0];
                                                                        if (_e993_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1193_ = buf_r[_e993_];
                                                                        let _e1194_ = (_e992_ + 34u);
                                                                        if (_e1194_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1197_ = buf_r[_e1194_];
                                                                        phi_1968_ = 1u;
                                                                        phi_1971_ = ((0.5f * _e1187_) + (_e1190_ * (_e1193_ + _e1197_)));
                                                                        loop {
                                                                            let _e1202_ = phi_1968_;
                                                                            let _e1204_ = phi_1971_;
                                                                            local_41_ = _e1204_;
                                                                            let _e1205_ = (_e1202_ < 8u);
                                                                            if _e1205_ {
                                                                                if _e1205_ {
                                                                                } else {
                                                                                    phi_12129_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1207_ = local_20_[_e1202_];
                                                                                let _e1208_ = (2u * _e1202_);
                                                                                let _e1209_ = (_e993_ - _e1208_);
                                                                                if (_e1209_ < 320u) {
                                                                                } else {
                                                                                    phi_12129_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1212_ = buf_r[_e1209_];
                                                                                let _e1214_ = (_e993_ - (30u - _e1208_));
                                                                                if (_e1214_ < 320u) {
                                                                                } else {
                                                                                    phi_12129_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1217_ = buf_r[_e1214_];
                                                                                phi_1969_ = (_e1202_ + 1u);
                                                                                phi_1972_ = (_e1204_ + (_e1207_ * (_e1212_ + _e1217_)));
                                                                            } else {
                                                                                phi_1969_ = u32();
                                                                                phi_1972_ = f32();
                                                                            }
                                                                            let _e1223_ = phi_1969_;
                                                                            let _e1225_ = phi_1972_;
                                                                            phi_1968_ = _e1223_;
                                                                            phi_1971_ = _e1225_;
                                                                            phi_12129_ = _e1181_;
                                                                            if !(_e1205_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1228_ = phi_12129_;
                                                                        if _e1228_ {
                                                                            break;
                                                                        }
                                                                        let _e1230_ = local_41_;
                                                                        let _e1231_ = bitcast<u32>(_e1230_);
                                                                        let _e1232_ = (_e1231_ & 2139095040u);
                                                                        if (_e1232_ == 2139095040u) {
                                                                            phi_2019_ = true;
                                                                        } else {
                                                                            phi_2019_ = (_e1232_ == 0u);
                                                                        }
                                                                        let _e1236_ = phi_2019_;
                                                                        phi_2232_ = bitcast<f32>(select(_e1231_, 0u, _e1236_));
                                                                    } else {
                                                                        if (_e175_ == 2u) {
                                                                            local_21_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e1240_ = (_e992_ + 33u);
                                                                            if (_e1240_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1243_ = buf_r[_e1240_];
                                                                            let _e1246_ = local_21_[0];
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1249_ = buf_r[_e993_];
                                                                            let _e1250_ = (_e992_ + 2u);
                                                                            if (_e1250_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1253_ = buf_r[_e1250_];
                                                                            phi_2059_ = 1u;
                                                                            phi_2062_ = ((0.5f * _e1243_) + (_e1246_ * (_e1249_ + _e1253_)));
                                                                            loop {
                                                                                let _e1258_ = phi_2059_;
                                                                                let _e1260_ = phi_2062_;
                                                                                local_42_ = _e1260_;
                                                                                let _e1261_ = (_e1258_ < 16u);
                                                                                if _e1261_ {
                                                                                    if _e1261_ {
                                                                                    } else {
                                                                                        phi_12126_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1263_ = local_21_[_e1258_];
                                                                                    let _e1264_ = (2u * _e1258_);
                                                                                    let _e1265_ = (_e993_ - _e1264_);
                                                                                    if (_e1265_ < 320u) {
                                                                                    } else {
                                                                                        phi_12126_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1268_ = buf_r[_e1265_];
                                                                                    let _e1270_ = (_e993_ - (62u - _e1264_));
                                                                                    if (_e1270_ < 320u) {
                                                                                    } else {
                                                                                        phi_12126_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1273_ = buf_r[_e1270_];
                                                                                    phi_2060_ = (_e1258_ + 1u);
                                                                                    phi_2063_ = (_e1260_ + (_e1263_ * (_e1268_ + _e1273_)));
                                                                                } else {
                                                                                    phi_2060_ = u32();
                                                                                    phi_2063_ = f32();
                                                                                }
                                                                                let _e1279_ = phi_2060_;
                                                                                let _e1281_ = phi_2063_;
                                                                                phi_2059_ = _e1279_;
                                                                                phi_2062_ = _e1281_;
                                                                                phi_12126_ = _e1181_;
                                                                                if !(_e1261_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1284_ = phi_12126_;
                                                                            if _e1284_ {
                                                                                break;
                                                                            }
                                                                            let _e1286_ = local_42_;
                                                                            let _e1287_ = bitcast<u32>(_e1286_);
                                                                            let _e1288_ = (_e1287_ & 2139095040u);
                                                                            if (_e1288_ == 2139095040u) {
                                                                                phi_2110_ = true;
                                                                            } else {
                                                                                phi_2110_ = (_e1288_ == 0u);
                                                                            }
                                                                            let _e1292_ = phi_2110_;
                                                                            phi_2231_ = bitcast<f32>(select(_e1287_, 0u, _e1292_));
                                                                        } else {
                                                                            if _e176_ {
                                                                                local_22_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e1295_ = (_e992_ + 53u);
                                                                                if (_e1295_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1298_ = buf_r[_e1295_];
                                                                                let _e1301_ = local_22_[0];
                                                                                if (_e993_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1304_ = buf_r[_e993_];
                                                                                let _e1305_ = (_e992_ + 42u);
                                                                                if (_e1305_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1308_ = buf_r[_e1305_];
                                                                                phi_2150_ = 1u;
                                                                                phi_2153_ = ((0.5f * _e1298_) + (_e1301_ * (_e1304_ + _e1308_)));
                                                                                loop {
                                                                                    let _e1313_ = phi_2150_;
                                                                                    let _e1315_ = phi_2153_;
                                                                                    local_43_ = _e1315_;
                                                                                    let _e1316_ = (_e1313_ < 6u);
                                                                                    if _e1316_ {
                                                                                        if _e1316_ {
                                                                                        } else {
                                                                                            phi_12112_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1318_ = local_22_[_e1313_];
                                                                                        let _e1319_ = (2u * _e1313_);
                                                                                        let _e1320_ = (_e993_ - _e1319_);
                                                                                        if (_e1320_ < 320u) {
                                                                                        } else {
                                                                                            phi_12112_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1323_ = buf_r[_e1320_];
                                                                                        let _e1325_ = (_e993_ - (22u - _e1319_));
                                                                                        if (_e1325_ < 320u) {
                                                                                        } else {
                                                                                            phi_12112_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1328_ = buf_r[_e1325_];
                                                                                        phi_2151_ = (_e1313_ + 1u);
                                                                                        phi_2154_ = (_e1315_ + (_e1318_ * (_e1323_ + _e1328_)));
                                                                                    } else {
                                                                                        phi_2151_ = u32();
                                                                                        phi_2154_ = f32();
                                                                                    }
                                                                                    let _e1334_ = phi_2151_;
                                                                                    let _e1336_ = phi_2154_;
                                                                                    phi_2150_ = _e1334_;
                                                                                    phi_2153_ = _e1336_;
                                                                                    phi_12112_ = _e1181_;
                                                                                    if !(_e1316_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e1339_ = phi_12112_;
                                                                                if _e1339_ {
                                                                                    break;
                                                                                }
                                                                                let _e1341_ = local_43_;
                                                                                let _e1342_ = bitcast<u32>(_e1341_);
                                                                                let _e1343_ = (_e1342_ & 2139095040u);
                                                                                if (_e1343_ == 2139095040u) {
                                                                                    phi_2201_ = true;
                                                                                } else {
                                                                                    phi_2201_ = (_e1343_ == 0u);
                                                                                }
                                                                                let _e1347_ = phi_2201_;
                                                                                phi_2230_ = bitcast<f32>(select(_e1342_, 0u, _e1347_));
                                                                            } else {
                                                                                if (_e993_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1352_ = buf_r[_e993_];
                                                                                let _e1353_ = bitcast<u32>(_e1352_);
                                                                                let _e1354_ = (_e1353_ & 2139095040u);
                                                                                if (_e1354_ == 2139095040u) {
                                                                                    phi_2224_ = true;
                                                                                } else {
                                                                                    phi_2224_ = (_e1354_ == 0u);
                                                                                }
                                                                                let _e1358_ = phi_2224_;
                                                                                phi_2230_ = bitcast<f32>(select(_e1353_, 0u, _e1358_));
                                                                            }
                                                                            let _e1362_ = phi_2230_;
                                                                            phi_2231_ = _e1362_;
                                                                        }
                                                                        let _e1364_ = phi_2231_;
                                                                        phi_2232_ = _e1364_;
                                                                    }
                                                                    let _e1366_ = phi_2232_;
                                                                    phi_2233_ = _e1366_;
                                                                }
                                                                let _e1368_ = phi_2233_;
                                                                let _e1371_ = ((_e188_ + (_e910_ * _e148_)) + _e989_);
                                                                let _e1372_ = (_e1371_ < _e136_);
                                                                if _e1372_ {
                                                                    if _e1372_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1371_] = _e1183_;
                                                                }
                                                                if _e170_ {
                                                                } else {
                                                                    let _e1378_ = ((_e188_ + ((_e910_ + 1u) * _e148_)) + _e989_);
                                                                    let _e1379_ = (_e1378_ < _e136_);
                                                                    if _e1379_ {
                                                                        if _e1379_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1378_] = _e1368_;
                                                                    }
                                                                    let _e1382_ = (_e165_ + _e910_);
                                                                    let _e1385_ = ((_e188_ + (_e1382_ * _e148_)) + _e989_);
                                                                    let _e1386_ = (_e1385_ < _e136_);
                                                                    if _e1386_ {
                                                                        if _e1386_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1385_] = _e1183_;
                                                                    }
                                                                    let _e1392_ = ((_e188_ + ((_e1382_ + 1u) * _e148_)) + _e989_);
                                                                    let _e1393_ = (_e1392_ < _e136_);
                                                                    if _e1393_ {
                                                                        if _e1393_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1392_] = _e1368_;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    } else {
                                                        if (_e911_ < _e148_) {
                                                            if _e933_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1397_ = buf_l[_e932_];
                                                            if _e933_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1398_ = buf_r[_e932_];
                                                            let _e1401_ = ((_e188_ + (_e910_ * _e148_)) + _e911_);
                                                            let _e1402_ = (_e1401_ < _e136_);
                                                            if _e1402_ {
                                                                if _e1402_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e1401_] = _e1397_;
                                                            }
                                                            if _e170_ {
                                                            } else {
                                                                let _e1408_ = ((_e188_ + ((_e910_ + 1u) * _e148_)) + _e911_);
                                                                let _e1409_ = (_e1408_ < _e136_);
                                                                if _e1409_ {
                                                                    if _e1409_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1408_] = _e1398_;
                                                                }
                                                                let _e1412_ = (_e165_ + _e910_);
                                                                let _e1415_ = ((_e188_ + (_e1412_ * _e148_)) + _e911_);
                                                                let _e1416_ = (_e1415_ < _e136_);
                                                                if _e1416_ {
                                                                    if _e1416_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1415_] = _e1397_;
                                                                }
                                                                let _e1422_ = ((_e188_ + ((_e1412_ + 1u) * _e148_)) + _e911_);
                                                                let _e1423_ = (_e1422_ < _e136_);
                                                                if _e1423_ {
                                                                    if _e1423_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1422_] = _e1398_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                if (_e161_ == 2u) {
                                    let _e1429_ = uniforms.member.member_6_;
                                    let _e1431_ = ((_e1429_ & 1u) != 0u);
                                    let _e1434_ = uniforms.member.member_5_;
                                    let _e1435_ = (_e1434_ == 3u);
                                    let _e1436_ = select(1u, 2u, _e1435_);
                                    let _e1441_ = (_e124_.x * 256u);
                                    if (_e124_.y >= _e151_) {
                                    } else {
                                        if (_e124_.z >= _e154_) {
                                        } else {
                                            if (_e1441_ >= _e145_) {
                                            } else {
                                                let _e1446_ = ((_e124_.z * _e151_) + _e124_.y);
                                                let _e1447_ = select(6u, 3u, _e1431_);
                                                if (_e1434_ != 0u) {
                                                    phi_2425_ = (_e1441_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_2425_ = _e1441_;
                                                }
                                                let _e1451_ = phi_2425_;
                                                let _e1452_ = (_e1451_ + _e142_);
                                                if (_e1452_ < _e148_) {
                                                    let _e1455_ = ((_e124_.z * _e148_) + _e1452_);
                                                    let _e1456_ = (_e1455_ < _e134_);
                                                    if _e1456_ {
                                                        if _e1456_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1459_ = dry_or_upstream_adj.member[_e1455_];
                                                        phi_2444_ = _e1459_;
                                                    } else {
                                                        phi_2444_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1461_ = phi_2444_;
                                                    phi_2445_ = _e1461_;
                                                } else {
                                                    phi_2445_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e1463_ = phi_2445_;
                                                let _e1465_ = bitcast<u32>(_e1463_.x);
                                                let _e1466_ = (_e1465_ & 2139095040u);
                                                if (_e1466_ == 2139095040u) {
                                                    phi_2457_ = true;
                                                } else {
                                                    phi_2457_ = (_e1466_ == 0u);
                                                }
                                                let _e1470_ = phi_2457_;
                                                let _e1473_ = (_e142_ < 320u);
                                                if _e1473_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e142_] = bitcast<f32>(select(_e1465_, 0u, _e1470_));
                                                if _e1431_ {
                                                    phi_2489_ = 0f;
                                                } else {
                                                    let _e1476_ = bitcast<u32>(_e1463_.y);
                                                    let _e1477_ = (_e1476_ & 2139095040u);
                                                    if (_e1477_ == 2139095040u) {
                                                        phi_2483_ = true;
                                                    } else {
                                                        phi_2483_ = (_e1477_ == 0u);
                                                    }
                                                    let _e1481_ = phi_2483_;
                                                    phi_2489_ = bitcast<f32>(select(_e1476_, 0u, _e1481_));
                                                }
                                                let _e1485_ = phi_2489_;
                                                if _e1473_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e142_] = _e1485_;
                                                if (_e142_ < 64u) {
                                                    let _e1489_ = ((_e1451_ + 256u) + _e142_);
                                                    if (_e1489_ < _e148_) {
                                                        let _e1492_ = ((_e124_.z * _e148_) + _e1489_);
                                                        let _e1493_ = (_e1492_ < _e134_);
                                                        if _e1493_ {
                                                            if _e1493_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1496_ = dry_or_upstream_adj.member[_e1492_];
                                                            phi_2519_ = _e1496_;
                                                        } else {
                                                            phi_2519_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e1498_ = phi_2519_;
                                                        phi_2520_ = _e1498_;
                                                    } else {
                                                        phi_2520_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1500_ = phi_2520_;
                                                    let _e1502_ = bitcast<u32>(_e1500_.x);
                                                    let _e1503_ = (_e1502_ & 2139095040u);
                                                    if (_e1503_ == 2139095040u) {
                                                        phi_2532_ = true;
                                                    } else {
                                                        phi_2532_ = (_e1503_ == 0u);
                                                    }
                                                    let _e1507_ = phi_2532_;
                                                    let _e1510_ = (256u + _e142_);
                                                    let _e1511_ = (_e1510_ < 320u);
                                                    if _e1511_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e1510_] = bitcast<f32>(select(_e1502_, 0u, _e1507_));
                                                    if _e1431_ {
                                                        phi_2565_ = 0f;
                                                    } else {
                                                        let _e1514_ = bitcast<u32>(_e1500_.y);
                                                        let _e1515_ = (_e1514_ & 2139095040u);
                                                        if (_e1515_ == 2139095040u) {
                                                            phi_2559_ = true;
                                                        } else {
                                                            phi_2559_ = (_e1515_ == 0u);
                                                        }
                                                        let _e1519_ = phi_2559_;
                                                        phi_2565_ = bitcast<f32>(select(_e1514_, 0u, _e1519_));
                                                    }
                                                    let _e1523_ = phi_2565_;
                                                    if _e1511_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e1510_] = _e1523_;
                                                }
                                                workgroupBarrier();
                                                let _e1525_ = (_e1441_ + _e142_);
                                                let _e1526_ = (_e1525_ < _e145_);
                                                if _e1526_ {
                                                    if (_e1434_ == 0u) {
                                                        let _e1528_ = (_e1525_ - _e1451_);
                                                        let _e1529_ = (_e1528_ < 320u);
                                                        if _e1529_ {
                                                            if _e1529_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1531_ = buf_l[_e1528_];
                                                            let _e1532_ = bitcast<u32>(_e1531_);
                                                            let _e1533_ = (_e1532_ & 2139095040u);
                                                            if (_e1533_ == 2139095040u) {
                                                                phi_2604_ = true;
                                                            } else {
                                                                phi_2604_ = (_e1533_ == 0u);
                                                            }
                                                            let _e1537_ = phi_2604_;
                                                            phi_2610_ = bitcast<f32>(select(_e1532_, 0u, _e1537_));
                                                        } else {
                                                            phi_2610_ = 0f;
                                                        }
                                                        let _e1541_ = phi_2610_;
                                                        phi_11495_ = false;
                                                        phi_2895_ = _e1541_;
                                                    } else {
                                                        let _e1543_ = ((_e1525_ & 1u) != 0u);
                                                        if (_e1434_ == 1u) {
                                                            if _e1543_ {
                                                                let _e1548_ = (((_e1525_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                if (_e1548_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1551_ = buf_l[_e1548_];
                                                                let _e1553_ = bitcast<u32>((0.5f * _e1551_));
                                                                let _e1554_ = (_e1553_ & 2139095040u);
                                                                if (_e1554_ == 2139095040u) {
                                                                    phi_2641_ = true;
                                                                } else {
                                                                    phi_2641_ = (_e1554_ == 0u);
                                                                }
                                                                let _e1558_ = phi_2641_;
                                                                phi_11500_ = false;
                                                                phi_2705_ = bitcast<f32>(select(_e1553_, 0u, _e1558_));
                                                            } else {
                                                                local_15_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e1563_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                phi_2650_ = 0u;
                                                                phi_2653_ = 0f;
                                                                loop {
                                                                    let _e1565_ = phi_2650_;
                                                                    let _e1567_ = phi_2653_;
                                                                    local_44_ = _e1567_;
                                                                    let _e1568_ = (_e1565_ < 8u);
                                                                    if _e1568_ {
                                                                        if _e1568_ {
                                                                        } else {
                                                                            phi_11488_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1570_ = local_15_[_e1565_];
                                                                        let _e1571_ = (_e1563_ + _e1565_);
                                                                        if (_e1571_ < 320u) {
                                                                        } else {
                                                                            phi_11488_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1574_ = buf_l[_e1571_];
                                                                        let _e1576_ = ((_e1563_ + 15u) - _e1565_);
                                                                        if (_e1576_ < 320u) {
                                                                        } else {
                                                                            phi_11488_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1579_ = buf_l[_e1576_];
                                                                        phi_2651_ = (_e1565_ + 1u);
                                                                        phi_2654_ = (_e1567_ + (_e1570_ * (_e1574_ + _e1579_)));
                                                                    } else {
                                                                        phi_2651_ = u32();
                                                                        phi_2654_ = f32();
                                                                    }
                                                                    let _e1585_ = phi_2651_;
                                                                    let _e1587_ = phi_2654_;
                                                                    phi_2650_ = _e1585_;
                                                                    phi_2653_ = _e1587_;
                                                                    phi_11488_ = false;
                                                                    if !(_e1568_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1590_ = phi_11488_;
                                                                if _e1590_ {
                                                                    break;
                                                                }
                                                                let _e1592_ = local_44_;
                                                                let _e1593_ = bitcast<u32>(_e1592_);
                                                                let _e1594_ = (_e1593_ & 2139095040u);
                                                                if (_e1594_ == 2139095040u) {
                                                                    phi_2699_ = true;
                                                                } else {
                                                                    phi_2699_ = (_e1594_ == 0u);
                                                                }
                                                                let _e1598_ = phi_2699_;
                                                                phi_11500_ = _e1590_;
                                                                phi_2705_ = bitcast<f32>(select(_e1593_, 0u, _e1598_));
                                                            }
                                                            let _e1602_ = phi_11500_;
                                                            let _e1604_ = phi_2705_;
                                                            phi_11499_ = _e1602_;
                                                            phi_2894_ = _e1604_;
                                                        } else {
                                                            if (_e1434_ == 2u) {
                                                                if _e1543_ {
                                                                    let _e1609_ = (((_e1525_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1609_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1612_ = buf_l[_e1609_];
                                                                    let _e1614_ = bitcast<u32>((0.5f * _e1612_));
                                                                    let _e1615_ = (_e1614_ & 2139095040u);
                                                                    if (_e1615_ == 2139095040u) {
                                                                        phi_2734_ = true;
                                                                    } else {
                                                                        phi_2734_ = (_e1615_ == 0u);
                                                                    }
                                                                    let _e1619_ = phi_2734_;
                                                                    phi_11506_ = false;
                                                                    phi_2798_ = bitcast<f32>(select(_e1614_, 0u, _e1619_));
                                                                } else {
                                                                    local_16_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e1624_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_2743_ = 0u;
                                                                    phi_2746_ = 0f;
                                                                    loop {
                                                                        let _e1626_ = phi_2743_;
                                                                        let _e1628_ = phi_2746_;
                                                                        local_45_ = _e1628_;
                                                                        let _e1629_ = (_e1626_ < 16u);
                                                                        if _e1629_ {
                                                                            if _e1629_ {
                                                                            } else {
                                                                                phi_11485_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1631_ = local_16_[_e1626_];
                                                                            let _e1632_ = (_e1624_ + _e1626_);
                                                                            if (_e1632_ < 320u) {
                                                                            } else {
                                                                                phi_11485_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1635_ = buf_l[_e1632_];
                                                                            let _e1637_ = ((_e1624_ + 31u) - _e1626_);
                                                                            if (_e1637_ < 320u) {
                                                                            } else {
                                                                                phi_11485_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1640_ = buf_l[_e1637_];
                                                                            phi_2744_ = (_e1626_ + 1u);
                                                                            phi_2747_ = (_e1628_ + (_e1631_ * (_e1635_ + _e1640_)));
                                                                        } else {
                                                                            phi_2744_ = u32();
                                                                            phi_2747_ = f32();
                                                                        }
                                                                        let _e1646_ = phi_2744_;
                                                                        let _e1648_ = phi_2747_;
                                                                        phi_2743_ = _e1646_;
                                                                        phi_2746_ = _e1648_;
                                                                        phi_11485_ = false;
                                                                        if !(_e1629_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1651_ = phi_11485_;
                                                                    if _e1651_ {
                                                                        break;
                                                                    }
                                                                    let _e1653_ = local_45_;
                                                                    let _e1654_ = bitcast<u32>(_e1653_);
                                                                    let _e1655_ = (_e1654_ & 2139095040u);
                                                                    if (_e1655_ == 2139095040u) {
                                                                        phi_2792_ = true;
                                                                    } else {
                                                                        phi_2792_ = (_e1655_ == 0u);
                                                                    }
                                                                    let _e1659_ = phi_2792_;
                                                                    phi_11506_ = _e1651_;
                                                                    phi_2798_ = bitcast<f32>(select(_e1654_, 0u, _e1659_));
                                                                }
                                                                let _e1663_ = phi_11506_;
                                                                let _e1665_ = phi_2798_;
                                                                phi_11505_ = _e1663_;
                                                                phi_2893_ = _e1665_;
                                                            } else {
                                                                if _e1435_ {
                                                                    if _e1543_ {
                                                                        let _e1669_ = (((_e1525_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e1669_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1672_ = buf_l[_e1669_];
                                                                        let _e1674_ = bitcast<u32>((0.5f * _e1672_));
                                                                        let _e1675_ = (_e1674_ & 2139095040u);
                                                                        if (_e1675_ == 2139095040u) {
                                                                            phi_2827_ = true;
                                                                        } else {
                                                                            phi_2827_ = (_e1675_ == 0u);
                                                                        }
                                                                        let _e1679_ = phi_2827_;
                                                                        phi_11512_ = false;
                                                                        phi_2891_ = bitcast<f32>(select(_e1674_, 0u, _e1679_));
                                                                    } else {
                                                                        local_17_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e1684_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_2836_ = 0u;
                                                                        phi_2839_ = 0f;
                                                                        loop {
                                                                            let _e1686_ = phi_2836_;
                                                                            let _e1688_ = phi_2839_;
                                                                            local_46_ = _e1688_;
                                                                            let _e1689_ = (_e1686_ < 6u);
                                                                            if _e1689_ {
                                                                                if _e1689_ {
                                                                                } else {
                                                                                    phi_11464_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1691_ = local_17_[_e1686_];
                                                                                let _e1692_ = (_e1684_ + _e1686_);
                                                                                if (_e1692_ < 320u) {
                                                                                } else {
                                                                                    phi_11464_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1695_ = buf_l[_e1692_];
                                                                                let _e1697_ = ((_e1684_ + 11u) - _e1686_);
                                                                                if (_e1697_ < 320u) {
                                                                                } else {
                                                                                    phi_11464_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1700_ = buf_l[_e1697_];
                                                                                phi_2837_ = (_e1686_ + 1u);
                                                                                phi_2840_ = (_e1688_ + (_e1691_ * (_e1695_ + _e1700_)));
                                                                            } else {
                                                                                phi_2837_ = u32();
                                                                                phi_2840_ = f32();
                                                                            }
                                                                            let _e1706_ = phi_2837_;
                                                                            let _e1708_ = phi_2840_;
                                                                            phi_2836_ = _e1706_;
                                                                            phi_2839_ = _e1708_;
                                                                            phi_11464_ = false;
                                                                            if !(_e1689_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1711_ = phi_11464_;
                                                                        if _e1711_ {
                                                                            break;
                                                                        }
                                                                        let _e1713_ = local_46_;
                                                                        let _e1714_ = bitcast<u32>(_e1713_);
                                                                        let _e1715_ = (_e1714_ & 2139095040u);
                                                                        if (_e1715_ == 2139095040u) {
                                                                            phi_2885_ = true;
                                                                        } else {
                                                                            phi_2885_ = (_e1715_ == 0u);
                                                                        }
                                                                        let _e1719_ = phi_2885_;
                                                                        phi_11512_ = _e1711_;
                                                                        phi_2891_ = bitcast<f32>(select(_e1714_, 0u, _e1719_));
                                                                    }
                                                                    let _e1723_ = phi_11512_;
                                                                    let _e1725_ = phi_2891_;
                                                                    phi_11511_ = _e1723_;
                                                                    phi_2892_ = _e1725_;
                                                                } else {
                                                                    phi_11511_ = false;
                                                                    phi_2892_ = 0f;
                                                                }
                                                                let _e1727_ = phi_11511_;
                                                                let _e1729_ = phi_2892_;
                                                                phi_11505_ = _e1727_;
                                                                phi_2893_ = _e1729_;
                                                            }
                                                            let _e1731_ = phi_11505_;
                                                            let _e1733_ = phi_2893_;
                                                            phi_11499_ = _e1731_;
                                                            phi_2894_ = _e1733_;
                                                        }
                                                        let _e1735_ = phi_11499_;
                                                        let _e1737_ = phi_2894_;
                                                        phi_11495_ = _e1735_;
                                                        phi_2895_ = _e1737_;
                                                    }
                                                    let _e1739_ = phi_11495_;
                                                    let _e1741_ = phi_2895_;
                                                    phi_11494_ = _e1739_;
                                                    phi_2896_ = _e1741_;
                                                } else {
                                                    phi_11494_ = false;
                                                    phi_2896_ = 0f;
                                                }
                                                let _e1743_ = phi_11494_;
                                                let _e1745_ = phi_2896_;
                                                if _e1526_ {
                                                    if _e1431_ {
                                                        phi_11528_ = _e1743_;
                                                        phi_3221_ = f32();
                                                    } else {
                                                        if (_e1434_ == 0u) {
                                                            let _e1747_ = (_e1525_ - _e1451_);
                                                            let _e1748_ = (_e1747_ < 320u);
                                                            if _e1748_ {
                                                                if _e1748_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1750_ = buf_r[_e1747_];
                                                                let _e1751_ = bitcast<u32>(_e1750_);
                                                                let _e1752_ = (_e1751_ & 2139095040u);
                                                                if (_e1752_ == 2139095040u) {
                                                                    phi_2929_ = true;
                                                                } else {
                                                                    phi_2929_ = (_e1752_ == 0u);
                                                                }
                                                                let _e1756_ = phi_2929_;
                                                                phi_2935_ = bitcast<f32>(select(_e1751_, 0u, _e1756_));
                                                            } else {
                                                                phi_2935_ = 0f;
                                                            }
                                                            let _e1760_ = phi_2935_;
                                                            phi_11529_ = _e1743_;
                                                            phi_3220_ = _e1760_;
                                                        } else {
                                                            let _e1762_ = ((_e1525_ & 1u) != 0u);
                                                            if (_e1434_ == 1u) {
                                                                if _e1762_ {
                                                                    let _e1767_ = (((_e1525_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1767_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1770_ = buf_r[_e1767_];
                                                                    let _e1772_ = bitcast<u32>((0.5f * _e1770_));
                                                                    let _e1773_ = (_e1772_ & 2139095040u);
                                                                    if (_e1773_ == 2139095040u) {
                                                                        phi_2966_ = true;
                                                                    } else {
                                                                        phi_2966_ = (_e1773_ == 0u);
                                                                    }
                                                                    let _e1777_ = phi_2966_;
                                                                    phi_11534_ = _e1743_;
                                                                    phi_3030_ = bitcast<f32>(select(_e1772_, 0u, _e1777_));
                                                                } else {
                                                                    local_12_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1782_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_2975_ = 0u;
                                                                    phi_2978_ = 0f;
                                                                    loop {
                                                                        let _e1784_ = phi_2975_;
                                                                        let _e1786_ = phi_2978_;
                                                                        local_47_ = _e1786_;
                                                                        let _e1787_ = (_e1784_ < 8u);
                                                                        if _e1787_ {
                                                                            if _e1787_ {
                                                                            } else {
                                                                                phi_11520_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1789_ = local_12_[_e1784_];
                                                                            let _e1790_ = (_e1782_ + _e1784_);
                                                                            if (_e1790_ < 320u) {
                                                                            } else {
                                                                                phi_11520_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1793_ = buf_r[_e1790_];
                                                                            let _e1795_ = ((_e1782_ + 15u) - _e1784_);
                                                                            if (_e1795_ < 320u) {
                                                                            } else {
                                                                                phi_11520_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1798_ = buf_r[_e1795_];
                                                                            phi_2976_ = (_e1784_ + 1u);
                                                                            phi_2979_ = (_e1786_ + (_e1789_ * (_e1793_ + _e1798_)));
                                                                        } else {
                                                                            phi_2976_ = u32();
                                                                            phi_2979_ = f32();
                                                                        }
                                                                        let _e1804_ = phi_2976_;
                                                                        let _e1806_ = phi_2979_;
                                                                        phi_2975_ = _e1804_;
                                                                        phi_2978_ = _e1806_;
                                                                        phi_11520_ = _e1743_;
                                                                        if !(_e1787_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1809_ = phi_11520_;
                                                                    if _e1809_ {
                                                                        break;
                                                                    }
                                                                    let _e1811_ = local_47_;
                                                                    let _e1812_ = bitcast<u32>(_e1811_);
                                                                    let _e1813_ = (_e1812_ & 2139095040u);
                                                                    if (_e1813_ == 2139095040u) {
                                                                        phi_3024_ = true;
                                                                    } else {
                                                                        phi_3024_ = (_e1813_ == 0u);
                                                                    }
                                                                    let _e1817_ = phi_3024_;
                                                                    phi_11534_ = _e1809_;
                                                                    phi_3030_ = bitcast<f32>(select(_e1812_, 0u, _e1817_));
                                                                }
                                                                let _e1821_ = phi_11534_;
                                                                let _e1823_ = phi_3030_;
                                                                phi_11533_ = _e1821_;
                                                                phi_3219_ = _e1823_;
                                                            } else {
                                                                if (_e1434_ == 2u) {
                                                                    if _e1762_ {
                                                                        let _e1828_ = (((_e1525_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e1828_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1831_ = buf_r[_e1828_];
                                                                        let _e1833_ = bitcast<u32>((0.5f * _e1831_));
                                                                        let _e1834_ = (_e1833_ & 2139095040u);
                                                                        if (_e1834_ == 2139095040u) {
                                                                            phi_3059_ = true;
                                                                        } else {
                                                                            phi_3059_ = (_e1834_ == 0u);
                                                                        }
                                                                        let _e1838_ = phi_3059_;
                                                                        phi_11540_ = _e1743_;
                                                                        phi_3123_ = bitcast<f32>(select(_e1833_, 0u, _e1838_));
                                                                    } else {
                                                                        local_13_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1843_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_3068_ = 0u;
                                                                        phi_3071_ = 0f;
                                                                        loop {
                                                                            let _e1845_ = phi_3068_;
                                                                            let _e1847_ = phi_3071_;
                                                                            local_48_ = _e1847_;
                                                                            let _e1848_ = (_e1845_ < 16u);
                                                                            if _e1848_ {
                                                                                if _e1848_ {
                                                                                } else {
                                                                                    phi_11517_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1850_ = local_13_[_e1845_];
                                                                                let _e1851_ = (_e1843_ + _e1845_);
                                                                                if (_e1851_ < 320u) {
                                                                                } else {
                                                                                    phi_11517_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1854_ = buf_r[_e1851_];
                                                                                let _e1856_ = ((_e1843_ + 31u) - _e1845_);
                                                                                if (_e1856_ < 320u) {
                                                                                } else {
                                                                                    phi_11517_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1859_ = buf_r[_e1856_];
                                                                                phi_3069_ = (_e1845_ + 1u);
                                                                                phi_3072_ = (_e1847_ + (_e1850_ * (_e1854_ + _e1859_)));
                                                                            } else {
                                                                                phi_3069_ = u32();
                                                                                phi_3072_ = f32();
                                                                            }
                                                                            let _e1865_ = phi_3069_;
                                                                            let _e1867_ = phi_3072_;
                                                                            phi_3068_ = _e1865_;
                                                                            phi_3071_ = _e1867_;
                                                                            phi_11517_ = _e1743_;
                                                                            if !(_e1848_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1870_ = phi_11517_;
                                                                        if _e1870_ {
                                                                            break;
                                                                        }
                                                                        let _e1872_ = local_48_;
                                                                        let _e1873_ = bitcast<u32>(_e1872_);
                                                                        let _e1874_ = (_e1873_ & 2139095040u);
                                                                        if (_e1874_ == 2139095040u) {
                                                                            phi_3117_ = true;
                                                                        } else {
                                                                            phi_3117_ = (_e1874_ == 0u);
                                                                        }
                                                                        let _e1878_ = phi_3117_;
                                                                        phi_11540_ = _e1870_;
                                                                        phi_3123_ = bitcast<f32>(select(_e1873_, 0u, _e1878_));
                                                                    }
                                                                    let _e1882_ = phi_11540_;
                                                                    let _e1884_ = phi_3123_;
                                                                    phi_11539_ = _e1882_;
                                                                    phi_3218_ = _e1884_;
                                                                } else {
                                                                    if _e1435_ {
                                                                        if _e1762_ {
                                                                            let _e1888_ = (((_e1525_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e1888_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1891_ = buf_r[_e1888_];
                                                                            let _e1893_ = bitcast<u32>((0.5f * _e1891_));
                                                                            let _e1894_ = (_e1893_ & 2139095040u);
                                                                            if (_e1894_ == 2139095040u) {
                                                                                phi_3152_ = true;
                                                                            } else {
                                                                                phi_3152_ = (_e1894_ == 0u);
                                                                            }
                                                                            let _e1898_ = phi_3152_;
                                                                            phi_11546_ = _e1743_;
                                                                            phi_3216_ = bitcast<f32>(select(_e1893_, 0u, _e1898_));
                                                                        } else {
                                                                            local_14_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1903_ = ((_e1525_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3161_ = 0u;
                                                                            phi_3164_ = 0f;
                                                                            loop {
                                                                                let _e1905_ = phi_3161_;
                                                                                let _e1907_ = phi_3164_;
                                                                                local_49_ = _e1907_;
                                                                                let _e1908_ = (_e1905_ < 6u);
                                                                                if _e1908_ {
                                                                                    if _e1908_ {
                                                                                    } else {
                                                                                        phi_11491_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1910_ = local_14_[_e1905_];
                                                                                    let _e1911_ = (_e1903_ + _e1905_);
                                                                                    if (_e1911_ < 320u) {
                                                                                    } else {
                                                                                        phi_11491_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1914_ = buf_r[_e1911_];
                                                                                    let _e1916_ = ((_e1903_ + 11u) - _e1905_);
                                                                                    if (_e1916_ < 320u) {
                                                                                    } else {
                                                                                        phi_11491_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1919_ = buf_r[_e1916_];
                                                                                    phi_3162_ = (_e1905_ + 1u);
                                                                                    phi_3165_ = (_e1907_ + (_e1910_ * (_e1914_ + _e1919_)));
                                                                                } else {
                                                                                    phi_3162_ = u32();
                                                                                    phi_3165_ = f32();
                                                                                }
                                                                                let _e1925_ = phi_3162_;
                                                                                let _e1927_ = phi_3165_;
                                                                                phi_3161_ = _e1925_;
                                                                                phi_3164_ = _e1927_;
                                                                                phi_11491_ = _e1743_;
                                                                                if !(_e1908_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1930_ = phi_11491_;
                                                                            if _e1930_ {
                                                                                break;
                                                                            }
                                                                            let _e1932_ = local_49_;
                                                                            let _e1933_ = bitcast<u32>(_e1932_);
                                                                            let _e1934_ = (_e1933_ & 2139095040u);
                                                                            if (_e1934_ == 2139095040u) {
                                                                                phi_3210_ = true;
                                                                            } else {
                                                                                phi_3210_ = (_e1934_ == 0u);
                                                                            }
                                                                            let _e1938_ = phi_3210_;
                                                                            phi_11546_ = _e1930_;
                                                                            phi_3216_ = bitcast<f32>(select(_e1933_, 0u, _e1938_));
                                                                        }
                                                                        let _e1942_ = phi_11546_;
                                                                        let _e1944_ = phi_3216_;
                                                                        phi_11545_ = _e1942_;
                                                                        phi_3217_ = _e1944_;
                                                                    } else {
                                                                        phi_11545_ = _e1743_;
                                                                        phi_3217_ = 0f;
                                                                    }
                                                                    let _e1946_ = phi_11545_;
                                                                    let _e1948_ = phi_3217_;
                                                                    phi_11539_ = _e1946_;
                                                                    phi_3218_ = _e1948_;
                                                                }
                                                                let _e1950_ = phi_11539_;
                                                                let _e1952_ = phi_3218_;
                                                                phi_11533_ = _e1950_;
                                                                phi_3219_ = _e1952_;
                                                            }
                                                            let _e1954_ = phi_11533_;
                                                            let _e1956_ = phi_3219_;
                                                            phi_11529_ = _e1954_;
                                                            phi_3220_ = _e1956_;
                                                        }
                                                        let _e1958_ = phi_11529_;
                                                        let _e1960_ = phi_3220_;
                                                        phi_11528_ = _e1958_;
                                                        phi_3221_ = _e1960_;
                                                    }
                                                    let _e1962_ = phi_11528_;
                                                    let _e1964_ = phi_3221_;
                                                    phi_11527_ = _e1962_;
                                                    phi_3222_ = _e1964_;
                                                } else {
                                                    phi_11527_ = _e1743_;
                                                    phi_3222_ = f32();
                                                }
                                                let _e1966_ = phi_11527_;
                                                let _e1968_ = phi_3222_;
                                                let _e1970_ = select(_e1968_, 0f, select(true, _e1431_, _e1526_));
                                                if _e1526_ {
                                                    let _e1971_ = (_e1525_ + _e1436_);
                                                    let _e1972_ = (_e1971_ < _e145_);
                                                    if _e1972_ {
                                                        if (_e1434_ == 0u) {
                                                            let _e1974_ = (_e1971_ - _e1451_);
                                                            let _e1975_ = (_e1974_ < 320u);
                                                            if _e1975_ {
                                                                if _e1975_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1977_ = buf_l[_e1974_];
                                                                let _e1978_ = bitcast<u32>(_e1977_);
                                                                let _e1979_ = (_e1978_ & 2139095040u);
                                                                if (_e1979_ == 2139095040u) {
                                                                    phi_3263_ = true;
                                                                } else {
                                                                    phi_3263_ = (_e1979_ == 0u);
                                                                }
                                                                let _e1983_ = phi_3263_;
                                                                phi_3269_ = bitcast<f32>(select(_e1978_, 0u, _e1983_));
                                                            } else {
                                                                phi_3269_ = 0f;
                                                            }
                                                            let _e1987_ = phi_3269_;
                                                            phi_11563_ = _e1966_;
                                                            phi_3554_ = _e1987_;
                                                        } else {
                                                            let _e1989_ = ((_e1971_ & 1u) != 0u);
                                                            if (_e1434_ == 1u) {
                                                                if _e1989_ {
                                                                    let _e1994_ = (((_e1971_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1994_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1997_ = buf_l[_e1994_];
                                                                    let _e1999_ = bitcast<u32>((0.5f * _e1997_));
                                                                    let _e2000_ = (_e1999_ & 2139095040u);
                                                                    if (_e2000_ == 2139095040u) {
                                                                        phi_3300_ = true;
                                                                    } else {
                                                                        phi_3300_ = (_e2000_ == 0u);
                                                                    }
                                                                    let _e2004_ = phi_3300_;
                                                                    phi_11568_ = _e1966_;
                                                                    phi_3364_ = bitcast<f32>(select(_e1999_, 0u, _e2004_));
                                                                } else {
                                                                    local_9_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e2009_ = ((_e1971_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_3309_ = 0u;
                                                                    phi_3312_ = 0f;
                                                                    loop {
                                                                        let _e2011_ = phi_3309_;
                                                                        let _e2013_ = phi_3312_;
                                                                        local_50_ = _e2013_;
                                                                        let _e2014_ = (_e2011_ < 8u);
                                                                        if _e2014_ {
                                                                            if _e2014_ {
                                                                            } else {
                                                                                phi_11554_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2016_ = local_9_[_e2011_];
                                                                            let _e2017_ = (_e2009_ + _e2011_);
                                                                            if (_e2017_ < 320u) {
                                                                            } else {
                                                                                phi_11554_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2020_ = buf_l[_e2017_];
                                                                            let _e2022_ = ((_e2009_ + 15u) - _e2011_);
                                                                            if (_e2022_ < 320u) {
                                                                            } else {
                                                                                phi_11554_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2025_ = buf_l[_e2022_];
                                                                            phi_3310_ = (_e2011_ + 1u);
                                                                            phi_3313_ = (_e2013_ + (_e2016_ * (_e2020_ + _e2025_)));
                                                                        } else {
                                                                            phi_3310_ = u32();
                                                                            phi_3313_ = f32();
                                                                        }
                                                                        let _e2031_ = phi_3310_;
                                                                        let _e2033_ = phi_3313_;
                                                                        phi_3309_ = _e2031_;
                                                                        phi_3312_ = _e2033_;
                                                                        phi_11554_ = _e1966_;
                                                                        if !(_e2014_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2036_ = phi_11554_;
                                                                    if _e2036_ {
                                                                        break;
                                                                    }
                                                                    let _e2038_ = local_50_;
                                                                    let _e2039_ = bitcast<u32>(_e2038_);
                                                                    let _e2040_ = (_e2039_ & 2139095040u);
                                                                    if (_e2040_ == 2139095040u) {
                                                                        phi_3358_ = true;
                                                                    } else {
                                                                        phi_3358_ = (_e2040_ == 0u);
                                                                    }
                                                                    let _e2044_ = phi_3358_;
                                                                    phi_11568_ = _e2036_;
                                                                    phi_3364_ = bitcast<f32>(select(_e2039_, 0u, _e2044_));
                                                                }
                                                                let _e2048_ = phi_11568_;
                                                                let _e2050_ = phi_3364_;
                                                                phi_11567_ = _e2048_;
                                                                phi_3553_ = _e2050_;
                                                            } else {
                                                                if (_e1434_ == 2u) {
                                                                    if _e1989_ {
                                                                        let _e2055_ = (((_e1971_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e2055_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2058_ = buf_l[_e2055_];
                                                                        let _e2060_ = bitcast<u32>((0.5f * _e2058_));
                                                                        let _e2061_ = (_e2060_ & 2139095040u);
                                                                        if (_e2061_ == 2139095040u) {
                                                                            phi_3393_ = true;
                                                                        } else {
                                                                            phi_3393_ = (_e2061_ == 0u);
                                                                        }
                                                                        let _e2065_ = phi_3393_;
                                                                        phi_11574_ = _e1966_;
                                                                        phi_3457_ = bitcast<f32>(select(_e2060_, 0u, _e2065_));
                                                                    } else {
                                                                        local_10_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e2070_ = ((_e1971_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_3402_ = 0u;
                                                                        phi_3405_ = 0f;
                                                                        loop {
                                                                            let _e2072_ = phi_3402_;
                                                                            let _e2074_ = phi_3405_;
                                                                            local_51_ = _e2074_;
                                                                            let _e2075_ = (_e2072_ < 16u);
                                                                            if _e2075_ {
                                                                                if _e2075_ {
                                                                                } else {
                                                                                    phi_11551_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2077_ = local_10_[_e2072_];
                                                                                let _e2078_ = (_e2070_ + _e2072_);
                                                                                if (_e2078_ < 320u) {
                                                                                } else {
                                                                                    phi_11551_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2081_ = buf_l[_e2078_];
                                                                                let _e2083_ = ((_e2070_ + 31u) - _e2072_);
                                                                                if (_e2083_ < 320u) {
                                                                                } else {
                                                                                    phi_11551_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2086_ = buf_l[_e2083_];
                                                                                phi_3403_ = (_e2072_ + 1u);
                                                                                phi_3406_ = (_e2074_ + (_e2077_ * (_e2081_ + _e2086_)));
                                                                            } else {
                                                                                phi_3403_ = u32();
                                                                                phi_3406_ = f32();
                                                                            }
                                                                            let _e2092_ = phi_3403_;
                                                                            let _e2094_ = phi_3406_;
                                                                            phi_3402_ = _e2092_;
                                                                            phi_3405_ = _e2094_;
                                                                            phi_11551_ = _e1966_;
                                                                            if !(_e2075_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2097_ = phi_11551_;
                                                                        if _e2097_ {
                                                                            break;
                                                                        }
                                                                        let _e2099_ = local_51_;
                                                                        let _e2100_ = bitcast<u32>(_e2099_);
                                                                        let _e2101_ = (_e2100_ & 2139095040u);
                                                                        if (_e2101_ == 2139095040u) {
                                                                            phi_3451_ = true;
                                                                        } else {
                                                                            phi_3451_ = (_e2101_ == 0u);
                                                                        }
                                                                        let _e2105_ = phi_3451_;
                                                                        phi_11574_ = _e2097_;
                                                                        phi_3457_ = bitcast<f32>(select(_e2100_, 0u, _e2105_));
                                                                    }
                                                                    let _e2109_ = phi_11574_;
                                                                    let _e2111_ = phi_3457_;
                                                                    phi_11573_ = _e2109_;
                                                                    phi_3552_ = _e2111_;
                                                                } else {
                                                                    if _e1435_ {
                                                                        if _e1989_ {
                                                                            let _e2115_ = (((_e1971_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e2115_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2118_ = buf_l[_e2115_];
                                                                            let _e2120_ = bitcast<u32>((0.5f * _e2118_));
                                                                            let _e2121_ = (_e2120_ & 2139095040u);
                                                                            if (_e2121_ == 2139095040u) {
                                                                                phi_3486_ = true;
                                                                            } else {
                                                                                phi_3486_ = (_e2121_ == 0u);
                                                                            }
                                                                            let _e2125_ = phi_3486_;
                                                                            phi_11580_ = _e1966_;
                                                                            phi_3550_ = bitcast<f32>(select(_e2120_, 0u, _e2125_));
                                                                        } else {
                                                                            local_11_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e2130_ = ((_e1971_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3495_ = 0u;
                                                                            phi_3498_ = 0f;
                                                                            loop {
                                                                                let _e2132_ = phi_3495_;
                                                                                let _e2134_ = phi_3498_;
                                                                                local_52_ = _e2134_;
                                                                                let _e2135_ = (_e2132_ < 6u);
                                                                                if _e2135_ {
                                                                                    if _e2135_ {
                                                                                    } else {
                                                                                        phi_11523_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2137_ = local_11_[_e2132_];
                                                                                    let _e2138_ = (_e2130_ + _e2132_);
                                                                                    if (_e2138_ < 320u) {
                                                                                    } else {
                                                                                        phi_11523_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2141_ = buf_l[_e2138_];
                                                                                    let _e2143_ = ((_e2130_ + 11u) - _e2132_);
                                                                                    if (_e2143_ < 320u) {
                                                                                    } else {
                                                                                        phi_11523_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2146_ = buf_l[_e2143_];
                                                                                    phi_3496_ = (_e2132_ + 1u);
                                                                                    phi_3499_ = (_e2134_ + (_e2137_ * (_e2141_ + _e2146_)));
                                                                                } else {
                                                                                    phi_3496_ = u32();
                                                                                    phi_3499_ = f32();
                                                                                }
                                                                                let _e2152_ = phi_3496_;
                                                                                let _e2154_ = phi_3499_;
                                                                                phi_3495_ = _e2152_;
                                                                                phi_3498_ = _e2154_;
                                                                                phi_11523_ = _e1966_;
                                                                                if !(_e2135_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2157_ = phi_11523_;
                                                                            if _e2157_ {
                                                                                break;
                                                                            }
                                                                            let _e2159_ = local_52_;
                                                                            let _e2160_ = bitcast<u32>(_e2159_);
                                                                            let _e2161_ = (_e2160_ & 2139095040u);
                                                                            if (_e2161_ == 2139095040u) {
                                                                                phi_3544_ = true;
                                                                            } else {
                                                                                phi_3544_ = (_e2161_ == 0u);
                                                                            }
                                                                            let _e2165_ = phi_3544_;
                                                                            phi_11580_ = _e2157_;
                                                                            phi_3550_ = bitcast<f32>(select(_e2160_, 0u, _e2165_));
                                                                        }
                                                                        let _e2169_ = phi_11580_;
                                                                        let _e2171_ = phi_3550_;
                                                                        phi_11579_ = _e2169_;
                                                                        phi_3551_ = _e2171_;
                                                                    } else {
                                                                        phi_11579_ = _e1966_;
                                                                        phi_3551_ = 0f;
                                                                    }
                                                                    let _e2173_ = phi_11579_;
                                                                    let _e2175_ = phi_3551_;
                                                                    phi_11573_ = _e2173_;
                                                                    phi_3552_ = _e2175_;
                                                                }
                                                                let _e2177_ = phi_11573_;
                                                                let _e2179_ = phi_3552_;
                                                                phi_11567_ = _e2177_;
                                                                phi_3553_ = _e2179_;
                                                            }
                                                            let _e2181_ = phi_11567_;
                                                            let _e2183_ = phi_3553_;
                                                            phi_11563_ = _e2181_;
                                                            phi_3554_ = _e2183_;
                                                        }
                                                        let _e2185_ = phi_11563_;
                                                        let _e2187_ = phi_3554_;
                                                        phi_11562_ = _e2185_;
                                                        phi_3555_ = _e2187_;
                                                    } else {
                                                        phi_11562_ = _e1966_;
                                                        phi_3555_ = f32();
                                                    }
                                                    let _e2189_ = phi_11562_;
                                                    let _e2191_ = phi_3555_;
                                                    phi_11561_ = _e2189_;
                                                    phi_3557_ = _e2191_;
                                                    phi_3558_ = select(true, false, _e1972_);
                                                } else {
                                                    phi_11561_ = _e1966_;
                                                    phi_3557_ = f32();
                                                    phi_3558_ = true;
                                                }
                                                let _e2194_ = phi_11561_;
                                                let _e2196_ = phi_3557_;
                                                let _e2198_ = phi_3558_;
                                                if _e1526_ {
                                                    if _e1431_ {
                                                        phi_11660_ = _e2194_;
                                                        phi_3895_ = f32();
                                                        phi_3896_ = true;
                                                    } else {
                                                        let _e2200_ = (_e1525_ + _e1436_);
                                                        let _e2201_ = (_e2200_ < _e145_);
                                                        if _e2201_ {
                                                            if (_e1434_ == 0u) {
                                                                let _e2203_ = (_e2200_ - _e1451_);
                                                                let _e2204_ = (_e2203_ < 320u);
                                                                if _e2204_ {
                                                                    if _e2204_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e2206_ = buf_r[_e2203_];
                                                                    let _e2207_ = bitcast<u32>(_e2206_);
                                                                    let _e2208_ = (_e2207_ & 2139095040u);
                                                                    if (_e2208_ == 2139095040u) {
                                                                        phi_3601_ = true;
                                                                    } else {
                                                                        phi_3601_ = (_e2208_ == 0u);
                                                                    }
                                                                    let _e2212_ = phi_3601_;
                                                                    phi_3607_ = bitcast<f32>(select(_e2207_, 0u, _e2212_));
                                                                } else {
                                                                    phi_3607_ = 0f;
                                                                }
                                                                let _e2216_ = phi_3607_;
                                                                phi_11662_ = _e2194_;
                                                                phi_3892_ = _e2216_;
                                                            } else {
                                                                let _e2218_ = ((_e2200_ & 1u) != 0u);
                                                                if (_e1434_ == 1u) {
                                                                    if _e2218_ {
                                                                        let _e2223_ = (((_e2200_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e2223_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2226_ = buf_r[_e2223_];
                                                                        let _e2228_ = bitcast<u32>((0.5f * _e2226_));
                                                                        let _e2229_ = (_e2228_ & 2139095040u);
                                                                        if (_e2229_ == 2139095040u) {
                                                                            phi_3638_ = true;
                                                                        } else {
                                                                            phi_3638_ = (_e2229_ == 0u);
                                                                        }
                                                                        let _e2233_ = phi_3638_;
                                                                        phi_11667_ = _e2194_;
                                                                        phi_3702_ = bitcast<f32>(select(_e2228_, 0u, _e2233_));
                                                                    } else {
                                                                        local_6_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e2238_ = ((_e2200_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_3647_ = 0u;
                                                                        phi_3650_ = 0f;
                                                                        loop {
                                                                            let _e2240_ = phi_3647_;
                                                                            let _e2242_ = phi_3650_;
                                                                            local_53_ = _e2242_;
                                                                            let _e2243_ = (_e2240_ < 8u);
                                                                            if _e2243_ {
                                                                                if _e2243_ {
                                                                                } else {
                                                                                    phi_11588_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2245_ = local_6_[_e2240_];
                                                                                let _e2246_ = (_e2238_ + _e2240_);
                                                                                if (_e2246_ < 320u) {
                                                                                } else {
                                                                                    phi_11588_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2249_ = buf_r[_e2246_];
                                                                                let _e2251_ = ((_e2238_ + 15u) - _e2240_);
                                                                                if (_e2251_ < 320u) {
                                                                                } else {
                                                                                    phi_11588_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2254_ = buf_r[_e2251_];
                                                                                phi_3648_ = (_e2240_ + 1u);
                                                                                phi_3651_ = (_e2242_ + (_e2245_ * (_e2249_ + _e2254_)));
                                                                            } else {
                                                                                phi_3648_ = u32();
                                                                                phi_3651_ = f32();
                                                                            }
                                                                            let _e2260_ = phi_3648_;
                                                                            let _e2262_ = phi_3651_;
                                                                            phi_3647_ = _e2260_;
                                                                            phi_3650_ = _e2262_;
                                                                            phi_11588_ = _e2194_;
                                                                            if !(_e2243_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2265_ = phi_11588_;
                                                                        if _e2265_ {
                                                                            break;
                                                                        }
                                                                        let _e2267_ = local_53_;
                                                                        let _e2268_ = bitcast<u32>(_e2267_);
                                                                        let _e2269_ = (_e2268_ & 2139095040u);
                                                                        if (_e2269_ == 2139095040u) {
                                                                            phi_3696_ = true;
                                                                        } else {
                                                                            phi_3696_ = (_e2269_ == 0u);
                                                                        }
                                                                        let _e2273_ = phi_3696_;
                                                                        phi_11667_ = _e2265_;
                                                                        phi_3702_ = bitcast<f32>(select(_e2268_, 0u, _e2273_));
                                                                    }
                                                                    let _e2277_ = phi_11667_;
                                                                    let _e2279_ = phi_3702_;
                                                                    phi_11666_ = _e2277_;
                                                                    phi_3891_ = _e2279_;
                                                                } else {
                                                                    if (_e1434_ == 2u) {
                                                                        if _e2218_ {
                                                                            let _e2284_ = (((_e2200_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e2284_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2287_ = buf_r[_e2284_];
                                                                            let _e2289_ = bitcast<u32>((0.5f * _e2287_));
                                                                            let _e2290_ = (_e2289_ & 2139095040u);
                                                                            if (_e2290_ == 2139095040u) {
                                                                                phi_3731_ = true;
                                                                            } else {
                                                                                phi_3731_ = (_e2290_ == 0u);
                                                                            }
                                                                            let _e2294_ = phi_3731_;
                                                                            phi_11673_ = _e2194_;
                                                                            phi_3795_ = bitcast<f32>(select(_e2289_, 0u, _e2294_));
                                                                        } else {
                                                                            local_7_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e2299_ = ((_e2200_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3740_ = 0u;
                                                                            phi_3743_ = 0f;
                                                                            loop {
                                                                                let _e2301_ = phi_3740_;
                                                                                let _e2303_ = phi_3743_;
                                                                                local_54_ = _e2303_;
                                                                                let _e2304_ = (_e2301_ < 16u);
                                                                                if _e2304_ {
                                                                                    if _e2304_ {
                                                                                    } else {
                                                                                        phi_11585_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2306_ = local_7_[_e2301_];
                                                                                    let _e2307_ = (_e2299_ + _e2301_);
                                                                                    if (_e2307_ < 320u) {
                                                                                    } else {
                                                                                        phi_11585_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2310_ = buf_r[_e2307_];
                                                                                    let _e2312_ = ((_e2299_ + 31u) - _e2301_);
                                                                                    if (_e2312_ < 320u) {
                                                                                    } else {
                                                                                        phi_11585_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2315_ = buf_r[_e2312_];
                                                                                    phi_3741_ = (_e2301_ + 1u);
                                                                                    phi_3744_ = (_e2303_ + (_e2306_ * (_e2310_ + _e2315_)));
                                                                                } else {
                                                                                    phi_3741_ = u32();
                                                                                    phi_3744_ = f32();
                                                                                }
                                                                                let _e2321_ = phi_3741_;
                                                                                let _e2323_ = phi_3744_;
                                                                                phi_3740_ = _e2321_;
                                                                                phi_3743_ = _e2323_;
                                                                                phi_11585_ = _e2194_;
                                                                                if !(_e2304_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2326_ = phi_11585_;
                                                                            if _e2326_ {
                                                                                break;
                                                                            }
                                                                            let _e2328_ = local_54_;
                                                                            let _e2329_ = bitcast<u32>(_e2328_);
                                                                            let _e2330_ = (_e2329_ & 2139095040u);
                                                                            if (_e2330_ == 2139095040u) {
                                                                                phi_3789_ = true;
                                                                            } else {
                                                                                phi_3789_ = (_e2330_ == 0u);
                                                                            }
                                                                            let _e2334_ = phi_3789_;
                                                                            phi_11673_ = _e2326_;
                                                                            phi_3795_ = bitcast<f32>(select(_e2329_, 0u, _e2334_));
                                                                        }
                                                                        let _e2338_ = phi_11673_;
                                                                        let _e2340_ = phi_3795_;
                                                                        phi_11672_ = _e2338_;
                                                                        phi_3890_ = _e2340_;
                                                                    } else {
                                                                        if _e1435_ {
                                                                            if _e2218_ {
                                                                                let _e2344_ = (((_e2200_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                                if (_e2344_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e2347_ = buf_r[_e2344_];
                                                                                let _e2349_ = bitcast<u32>((0.5f * _e2347_));
                                                                                let _e2350_ = (_e2349_ & 2139095040u);
                                                                                if (_e2350_ == 2139095040u) {
                                                                                    phi_3824_ = true;
                                                                                } else {
                                                                                    phi_3824_ = (_e2350_ == 0u);
                                                                                }
                                                                                let _e2354_ = phi_3824_;
                                                                                phi_11679_ = _e2194_;
                                                                                phi_3888_ = bitcast<f32>(select(_e2349_, 0u, _e2354_));
                                                                            } else {
                                                                                local_8_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e2359_ = ((_e2200_ >> bitcast<u32>(1i)) - _e1451_);
                                                                                phi_3833_ = 0u;
                                                                                phi_3836_ = 0f;
                                                                                loop {
                                                                                    let _e2361_ = phi_3833_;
                                                                                    let _e2363_ = phi_3836_;
                                                                                    local_55_ = _e2363_;
                                                                                    let _e2364_ = (_e2361_ < 6u);
                                                                                    if _e2364_ {
                                                                                        if _e2364_ {
                                                                                        } else {
                                                                                            phi_11557_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2366_ = local_8_[_e2361_];
                                                                                        let _e2367_ = (_e2359_ + _e2361_);
                                                                                        if (_e2367_ < 320u) {
                                                                                        } else {
                                                                                            phi_11557_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2370_ = buf_r[_e2367_];
                                                                                        let _e2372_ = ((_e2359_ + 11u) - _e2361_);
                                                                                        if (_e2372_ < 320u) {
                                                                                        } else {
                                                                                            phi_11557_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2375_ = buf_r[_e2372_];
                                                                                        phi_3834_ = (_e2361_ + 1u);
                                                                                        phi_3837_ = (_e2363_ + (_e2366_ * (_e2370_ + _e2375_)));
                                                                                    } else {
                                                                                        phi_3834_ = u32();
                                                                                        phi_3837_ = f32();
                                                                                    }
                                                                                    let _e2381_ = phi_3834_;
                                                                                    let _e2383_ = phi_3837_;
                                                                                    phi_3833_ = _e2381_;
                                                                                    phi_3836_ = _e2383_;
                                                                                    phi_11557_ = _e2194_;
                                                                                    if !(_e2364_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e2386_ = phi_11557_;
                                                                                if _e2386_ {
                                                                                    break;
                                                                                }
                                                                                let _e2388_ = local_55_;
                                                                                let _e2389_ = bitcast<u32>(_e2388_);
                                                                                let _e2390_ = (_e2389_ & 2139095040u);
                                                                                if (_e2390_ == 2139095040u) {
                                                                                    phi_3882_ = true;
                                                                                } else {
                                                                                    phi_3882_ = (_e2390_ == 0u);
                                                                                }
                                                                                let _e2394_ = phi_3882_;
                                                                                phi_11679_ = _e2386_;
                                                                                phi_3888_ = bitcast<f32>(select(_e2389_, 0u, _e2394_));
                                                                            }
                                                                            let _e2398_ = phi_11679_;
                                                                            let _e2400_ = phi_3888_;
                                                                            phi_11678_ = _e2398_;
                                                                            phi_3889_ = _e2400_;
                                                                        } else {
                                                                            phi_11678_ = _e2194_;
                                                                            phi_3889_ = 0f;
                                                                        }
                                                                        let _e2402_ = phi_11678_;
                                                                        let _e2404_ = phi_3889_;
                                                                        phi_11672_ = _e2402_;
                                                                        phi_3890_ = _e2404_;
                                                                    }
                                                                    let _e2406_ = phi_11672_;
                                                                    let _e2408_ = phi_3890_;
                                                                    phi_11666_ = _e2406_;
                                                                    phi_3891_ = _e2408_;
                                                                }
                                                                let _e2410_ = phi_11666_;
                                                                let _e2412_ = phi_3891_;
                                                                phi_11662_ = _e2410_;
                                                                phi_3892_ = _e2412_;
                                                            }
                                                            let _e2414_ = phi_11662_;
                                                            let _e2416_ = phi_3892_;
                                                            phi_11661_ = _e2414_;
                                                            phi_3893_ = _e2416_;
                                                        } else {
                                                            phi_11661_ = _e2194_;
                                                            phi_3893_ = f32();
                                                        }
                                                        let _e2418_ = phi_11661_;
                                                        let _e2420_ = phi_3893_;
                                                        phi_11660_ = _e2418_;
                                                        phi_3895_ = _e2420_;
                                                        phi_3896_ = select(true, false, _e2201_);
                                                    }
                                                    let _e2423_ = phi_11660_;
                                                    let _e2425_ = phi_3895_;
                                                    let _e2427_ = phi_3896_;
                                                    phi_11659_ = _e2423_;
                                                    phi_3897_ = _e2425_;
                                                    phi_3898_ = _e2427_;
                                                } else {
                                                    phi_11659_ = _e2194_;
                                                    phi_3897_ = f32();
                                                    phi_3898_ = true;
                                                }
                                                let _e2429_ = phi_11659_;
                                                let _e2431_ = phi_3897_;
                                                let _e2433_ = phi_3898_;
                                                workgroupBarrier();
                                                let _e2435_ = (_e1446_ * 16u);
                                                let _e2436_ = (_e2435_ < _e132_);
                                                if _e2436_ {
                                                    if _e2436_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2439_ = readout_params.member[_e2435_];
                                                    phi_3915_ = _e2439_;
                                                } else {
                                                    phi_3915_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2441_ = phi_3915_;
                                                let _e2442_ = (_e2435_ + 1u);
                                                let _e2443_ = (_e2442_ < _e132_);
                                                if _e2443_ {
                                                    if _e2443_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2446_ = readout_params.member[_e2442_];
                                                    phi_3928_ = _e2446_;
                                                } else {
                                                    phi_3928_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2448_ = phi_3928_;
                                                let _e2449_ = (_e2435_ + 2u);
                                                let _e2450_ = (_e2449_ < _e132_);
                                                if _e2450_ {
                                                    if _e2450_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2453_ = readout_params.member[_e2449_];
                                                    phi_3941_ = _e2453_;
                                                } else {
                                                    phi_3941_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2455_ = phi_3941_;
                                                local_18_[0] = _e2441_;
                                                local_18_[1] = _e2448_;
                                                local_18_[2] = _e2455_;
                                                let _e2459_ = (_e2435_ + 3u);
                                                let _e2460_ = (_e2459_ < _e132_);
                                                if _e2460_ {
                                                    if _e2460_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2463_ = readout_params.member[_e2459_];
                                                    phi_3957_ = _e2463_;
                                                } else {
                                                    phi_3957_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2465_ = phi_3957_;
                                                let _e2466_ = (_e2435_ + 4u);
                                                let _e2467_ = (_e2466_ < _e132_);
                                                if _e2467_ {
                                                    if _e2467_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2470_ = readout_params.member[_e2466_];
                                                    phi_3970_ = _e2470_;
                                                } else {
                                                    phi_3970_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2472_ = phi_3970_;
                                                let _e2473_ = (_e2435_ + 5u);
                                                let _e2474_ = (_e2473_ < _e132_);
                                                if _e2474_ {
                                                    if _e2474_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2477_ = readout_params.member[_e2473_];
                                                    phi_3983_ = _e2477_;
                                                } else {
                                                    phi_3983_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2479_ = phi_3983_;
                                                let _e2480_ = (_e2435_ + 6u);
                                                let _e2481_ = (_e2480_ < _e132_);
                                                if _e2481_ {
                                                    if _e2481_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2484_ = readout_params.member[_e2480_];
                                                    phi_3996_ = _e2484_;
                                                } else {
                                                    phi_3996_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2486_ = phi_3996_;
                                                let _e2487_ = (_e2435_ + 7u);
                                                let _e2488_ = (_e2487_ < _e132_);
                                                if _e2488_ {
                                                    if _e2488_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2491_ = readout_params.member[_e2487_];
                                                    phi_4009_ = _e2491_;
                                                } else {
                                                    phi_4009_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2493_ = phi_4009_;
                                                let _e2494_ = (_e2435_ + 8u);
                                                let _e2495_ = (_e2494_ < _e132_);
                                                if _e2495_ {
                                                    if _e2495_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2498_ = readout_params.member[_e2494_];
                                                    phi_4022_ = _e2498_;
                                                } else {
                                                    phi_4022_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2500_ = phi_4022_;
                                                local_19_[0] = _e2486_;
                                                local_19_[1] = _e2493_;
                                                local_19_[2] = _e2500_;
                                                let _e2504_ = (_e2435_ + 9u);
                                                let _e2505_ = (_e2504_ < _e132_);
                                                if _e2505_ {
                                                    if _e2505_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2508_ = readout_params.member[_e2504_];
                                                    phi_4038_ = _e2508_;
                                                } else {
                                                    phi_4038_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2510_ = phi_4038_;
                                                let _e2511_ = (_e2435_ + 10u);
                                                let _e2512_ = (_e2511_ < _e132_);
                                                if _e2512_ {
                                                    if _e2512_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2515_ = readout_params.member[_e2511_];
                                                    phi_4051_ = _e2515_;
                                                } else {
                                                    phi_4051_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2517_ = phi_4051_;
                                                let _e2518_ = (_e2435_ + 11u);
                                                let _e2519_ = (_e2518_ < _e132_);
                                                if _e2519_ {
                                                    if _e2519_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2522_ = readout_params.member[_e2518_];
                                                    phi_4064_ = _e2522_;
                                                } else {
                                                    phi_4064_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2524_ = phi_4064_;
                                                let _e2525_ = (_e2435_ + 12u);
                                                let _e2526_ = (_e2525_ < _e132_);
                                                if _e2526_ {
                                                    if _e2526_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2529_ = readout_params.member[_e2525_];
                                                    phi_4077_ = _e2529_;
                                                } else {
                                                    phi_4077_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2531_ = phi_4077_;
                                                let _e2533_ = bitcast<u32>(_e2531_.x);
                                                let _e2534_ = (_e2533_ & 2139095040u);
                                                if (_e2534_ == 2139095040u) {
                                                    phi_4089_ = true;
                                                } else {
                                                    phi_4089_ = (_e2534_ == 0u);
                                                }
                                                let _e2538_ = phi_4089_;
                                                let _e2540_ = bitcast<f32>(select(_e2533_, 0u, _e2538_));
                                                if _e1526_ {
                                                    let _e2541_ = (_e1446_ * _e145_);
                                                    let _e2543_ = ((_e2541_ + _e1525_) * _e1447_);
                                                    let _e2544_ = (_e2543_ < _e128_);
                                                    if _e2544_ {
                                                        if _e2544_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2547_ = l2_taps.member[_e2543_];
                                                        phi_4116_ = _e2547_;
                                                    } else {
                                                        phi_4116_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2549_ = phi_4116_;
                                                    let _e2550_ = (_e2543_ + 1u);
                                                    let _e2551_ = (_e2550_ < _e128_);
                                                    if _e2551_ {
                                                        if _e2551_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2554_ = l2_taps.member[_e2550_];
                                                        phi_4129_ = _e2554_;
                                                    } else {
                                                        phi_4129_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2556_ = phi_4129_;
                                                    let _e2557_ = (_e2543_ + 2u);
                                                    let _e2558_ = (_e2557_ < _e128_);
                                                    if _e2558_ {
                                                        if _e2558_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2561_ = l2_taps.member[_e2557_];
                                                        phi_4142_ = _e2561_;
                                                    } else {
                                                        phi_4142_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2563_ = phi_4142_;
                                                    let _e2564_ = (_e2543_ < _e130_);
                                                    if _e2564_ {
                                                        if _e2564_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2567_ = l4_taps.member[_e2543_];
                                                        phi_4154_ = _e2567_;
                                                    } else {
                                                        phi_4154_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2569_ = phi_4154_;
                                                    let _e2570_ = (_e2550_ < _e130_);
                                                    if _e2570_ {
                                                        if _e2570_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2573_ = l4_taps.member[_e2550_];
                                                        phi_4167_ = _e2573_;
                                                    } else {
                                                        phi_4167_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2575_ = phi_4167_;
                                                    let _e2576_ = (_e2557_ < _e130_);
                                                    if _e2576_ {
                                                        if _e2576_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2579_ = l4_taps.member[_e2557_];
                                                        phi_4180_ = _e2579_;
                                                    } else {
                                                        phi_4180_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2581_ = phi_4180_;
                                                    let _e2582_ = (_e1745_ * _e2540_);
                                                    let _e2583_ = (select(_e2196_, 0f, _e2198_) * _e2540_);
                                                    let _e2639_ = (_e1525_ >= _e1436_);
                                                    if _e2639_ {
                                                        let _e2642_ = ((_e2541_ + (_e1525_ - _e1436_)) * _e1447_);
                                                        let _e2643_ = (_e2642_ < _e128_);
                                                        if _e2643_ {
                                                            if _e2643_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2646_ = l2_taps.member[_e2642_];
                                                            phi_4257_ = _e2646_;
                                                        } else {
                                                            phi_4257_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2648_ = phi_4257_;
                                                        let _e2649_ = (_e2642_ + 1u);
                                                        let _e2650_ = (_e2649_ < _e128_);
                                                        if _e2650_ {
                                                            if _e2650_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2653_ = l2_taps.member[_e2649_];
                                                            phi_4270_ = _e2653_;
                                                        } else {
                                                            phi_4270_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2655_ = phi_4270_;
                                                        let _e2656_ = (_e2642_ + 2u);
                                                        let _e2657_ = (_e2656_ < _e128_);
                                                        if _e2657_ {
                                                            if _e2657_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2660_ = l2_taps.member[_e2656_];
                                                            phi_4283_ = _e2660_;
                                                        } else {
                                                            phi_4283_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2662_ = phi_4283_;
                                                        let _e2663_ = local_18_[0];
                                                        let _e2664_ = local_18_[1];
                                                        let _e2665_ = local_18_[2];
                                                        phi_4337_ = (((((_e2648_.x * _e2663_.x) + (_e2655_.x * _e2664_.x)) + (_e2662_.x * _e2665_.x)) + (((_e2648_.y * _e2663_.y) + (_e2655_.y * _e2664_.y)) + (_e2662_.y * _e2665_.y))) + ((((_e2648_.z * _e2663_.z) + (_e2655_.z * _e2664_.z)) + (_e2662_.z * _e2665_.z)) + (((_e2648_.w * _e2663_.w) + (_e2655_.w * _e2664_.w)) + (_e2662_.w * _e2665_.w))));
                                                    } else {
                                                        phi_4337_ = 0f;
                                                    }
                                                    let _e2714_ = phi_4337_;
                                                    let _e2716_ = (_e1745_ * (_e2714_ + (((((_e2569_.x * _e2465_.x) + (_e2575_.x * _e2472_.x)) + (_e2581_.x * _e2479_.x)) + (((_e2569_.y * _e2465_.y) + (_e2575_.y * _e2472_.y)) + (_e2581_.y * _e2479_.y))) + ((((_e2569_.z * _e2465_.z) + (_e2575_.z * _e2472_.z)) + (_e2581_.z * _e2479_.z)) + (((_e2569_.w * _e2465_.w) + (_e2575_.w * _e2472_.w)) + (_e2581_.w * _e2479_.w))))));
                                                    let _e2721_ = bitcast<u32>((_e2465_.x * _e2582_));
                                                    let _e2722_ = (_e2721_ & 2139095040u);
                                                    if (_e2722_ == 2139095040u) {
                                                        phi_4359_ = true;
                                                    } else {
                                                        phi_4359_ = (_e2722_ == 0u);
                                                    }
                                                    let _e2726_ = phi_4359_;
                                                    let _e2729_ = bitcast<u32>((_e2465_.y * _e2582_));
                                                    let _e2730_ = (_e2729_ & 2139095040u);
                                                    if (_e2730_ == 2139095040u) {
                                                        phi_4375_ = true;
                                                    } else {
                                                        phi_4375_ = (_e2730_ == 0u);
                                                    }
                                                    let _e2734_ = phi_4375_;
                                                    let _e2737_ = bitcast<u32>((_e2465_.z * _e2582_));
                                                    let _e2738_ = (_e2737_ & 2139095040u);
                                                    if (_e2738_ == 2139095040u) {
                                                        phi_4391_ = true;
                                                    } else {
                                                        phi_4391_ = (_e2738_ == 0u);
                                                    }
                                                    let _e2742_ = phi_4391_;
                                                    let _e2745_ = bitcast<u32>((_e2465_.w * _e2582_));
                                                    let _e2746_ = (_e2745_ & 2139095040u);
                                                    if (_e2746_ == 2139095040u) {
                                                        phi_4407_ = true;
                                                    } else {
                                                        phi_4407_ = (_e2746_ == 0u);
                                                    }
                                                    let _e2750_ = phi_4407_;
                                                    let _e2754_ = (_e2543_ < _e138_);
                                                    if _e2754_ {
                                                        if _e2754_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2543_] = vec4<f32>(bitcast<f32>(select(_e2721_, 0u, _e2726_)), bitcast<f32>(select(_e2729_, 0u, _e2734_)), bitcast<f32>(select(_e2737_, 0u, _e2742_)), bitcast<f32>(select(_e2745_, 0u, _e2750_)));
                                                    }
                                                    let _e2761_ = bitcast<u32>((_e2472_.x * _e2582_));
                                                    let _e2762_ = (_e2761_ & 2139095040u);
                                                    if (_e2762_ == 2139095040u) {
                                                        phi_4443_ = true;
                                                    } else {
                                                        phi_4443_ = (_e2762_ == 0u);
                                                    }
                                                    let _e2766_ = phi_4443_;
                                                    let _e2769_ = bitcast<u32>((_e2472_.y * _e2582_));
                                                    let _e2770_ = (_e2769_ & 2139095040u);
                                                    if (_e2770_ == 2139095040u) {
                                                        phi_4459_ = true;
                                                    } else {
                                                        phi_4459_ = (_e2770_ == 0u);
                                                    }
                                                    let _e2774_ = phi_4459_;
                                                    let _e2777_ = bitcast<u32>((_e2472_.z * _e2582_));
                                                    let _e2778_ = (_e2777_ & 2139095040u);
                                                    if (_e2778_ == 2139095040u) {
                                                        phi_4475_ = true;
                                                    } else {
                                                        phi_4475_ = (_e2778_ == 0u);
                                                    }
                                                    let _e2782_ = phi_4475_;
                                                    let _e2785_ = bitcast<u32>((_e2472_.w * _e2582_));
                                                    let _e2786_ = (_e2785_ & 2139095040u);
                                                    if (_e2786_ == 2139095040u) {
                                                        phi_4491_ = true;
                                                    } else {
                                                        phi_4491_ = (_e2786_ == 0u);
                                                    }
                                                    let _e2790_ = phi_4491_;
                                                    let _e2794_ = (_e2550_ < _e138_);
                                                    if _e2794_ {
                                                        if _e2794_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2550_] = vec4<f32>(bitcast<f32>(select(_e2761_, 0u, _e2766_)), bitcast<f32>(select(_e2769_, 0u, _e2774_)), bitcast<f32>(select(_e2777_, 0u, _e2782_)), bitcast<f32>(select(_e2785_, 0u, _e2790_)));
                                                    }
                                                    let _e2801_ = bitcast<u32>((_e2479_.x * _e2582_));
                                                    let _e2802_ = (_e2801_ & 2139095040u);
                                                    if (_e2802_ == 2139095040u) {
                                                        phi_4527_ = true;
                                                    } else {
                                                        phi_4527_ = (_e2802_ == 0u);
                                                    }
                                                    let _e2806_ = phi_4527_;
                                                    let _e2809_ = bitcast<u32>((_e2479_.y * _e2582_));
                                                    let _e2810_ = (_e2809_ & 2139095040u);
                                                    if (_e2810_ == 2139095040u) {
                                                        phi_4543_ = true;
                                                    } else {
                                                        phi_4543_ = (_e2810_ == 0u);
                                                    }
                                                    let _e2814_ = phi_4543_;
                                                    let _e2817_ = bitcast<u32>((_e2479_.z * _e2582_));
                                                    let _e2818_ = (_e2817_ & 2139095040u);
                                                    if (_e2818_ == 2139095040u) {
                                                        phi_4559_ = true;
                                                    } else {
                                                        phi_4559_ = (_e2818_ == 0u);
                                                    }
                                                    let _e2822_ = phi_4559_;
                                                    let _e2825_ = bitcast<u32>((_e2479_.w * _e2582_));
                                                    let _e2826_ = (_e2825_ & 2139095040u);
                                                    if (_e2826_ == 2139095040u) {
                                                        phi_4575_ = true;
                                                    } else {
                                                        phi_4575_ = (_e2826_ == 0u);
                                                    }
                                                    let _e2830_ = phi_4575_;
                                                    let _e2834_ = (_e2557_ < _e138_);
                                                    if _e2834_ {
                                                        if _e2834_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2557_] = vec4<f32>(bitcast<f32>(select(_e2801_, 0u, _e2806_)), bitcast<f32>(select(_e2809_, 0u, _e2814_)), bitcast<f32>(select(_e2817_, 0u, _e2822_)), bitcast<f32>(select(_e2825_, 0u, _e2830_)));
                                                    }
                                                    phi_4593_ = 0u;
                                                    loop {
                                                        let _e2838_ = phi_4593_;
                                                        let _e2839_ = (_e2838_ < 3u);
                                                        if _e2839_ {
                                                            if _e2839_ {
                                                            } else {
                                                                phi_11591_ = true;
                                                                break;
                                                            }
                                                            let _e2841_ = local_18_[_e2838_];
                                                            let _e2850_ = bitcast<u32>((_e2841_.x * _e2583_));
                                                            let _e2851_ = (_e2850_ & 2139095040u);
                                                            if (_e2851_ == 2139095040u) {
                                                                phi_4627_ = true;
                                                            } else {
                                                                phi_4627_ = (_e2851_ == 0u);
                                                            }
                                                            let _e2855_ = phi_4627_;
                                                            let _e2858_ = bitcast<u32>((_e2841_.y * _e2583_));
                                                            let _e2859_ = (_e2858_ & 2139095040u);
                                                            if (_e2859_ == 2139095040u) {
                                                                phi_4643_ = true;
                                                            } else {
                                                                phi_4643_ = (_e2859_ == 0u);
                                                            }
                                                            let _e2863_ = phi_4643_;
                                                            let _e2866_ = bitcast<u32>((_e2841_.z * _e2583_));
                                                            let _e2867_ = (_e2866_ & 2139095040u);
                                                            if (_e2867_ == 2139095040u) {
                                                                phi_4659_ = true;
                                                            } else {
                                                                phi_4659_ = (_e2867_ == 0u);
                                                            }
                                                            let _e2871_ = phi_4659_;
                                                            let _e2874_ = bitcast<u32>((_e2841_.w * _e2583_));
                                                            let _e2875_ = (_e2874_ & 2139095040u);
                                                            if (_e2875_ == 2139095040u) {
                                                                phi_4675_ = true;
                                                            } else {
                                                                phi_4675_ = (_e2875_ == 0u);
                                                            }
                                                            let _e2879_ = phi_4675_;
                                                            let _e2883_ = ((_e2543_ + _e2838_) * 4u);
                                                            let _e2884_ = (_e2883_ < _e136_);
                                                            if _e2884_ {
                                                                if _e2884_ {
                                                                } else {
                                                                    phi_11591_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2883_] = bitcast<f32>(select(_e2850_, 0u, _e2855_));
                                                            }
                                                            let _e2887_ = (_e2883_ + 1u);
                                                            let _e2888_ = (_e2887_ < _e136_);
                                                            if _e2888_ {
                                                                if _e2888_ {
                                                                } else {
                                                                    phi_11591_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2887_] = bitcast<f32>(select(_e2858_, 0u, _e2863_));
                                                            }
                                                            let _e2891_ = (_e2883_ + 2u);
                                                            let _e2892_ = (_e2891_ < _e136_);
                                                            if _e2892_ {
                                                                if _e2892_ {
                                                                } else {
                                                                    phi_11591_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2891_] = bitcast<f32>(select(_e2866_, 0u, _e2871_));
                                                            }
                                                            let _e2895_ = (_e2883_ + 3u);
                                                            let _e2896_ = (_e2895_ < _e136_);
                                                            if _e2896_ {
                                                                if _e2896_ {
                                                                } else {
                                                                    phi_11591_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2895_] = bitcast<f32>(select(_e2874_, 0u, _e2879_));
                                                            }
                                                            phi_4594_ = (_e2838_ + 1u);
                                                        } else {
                                                            phi_4594_ = u32();
                                                        }
                                                        let _e2901_ = phi_4594_;
                                                        phi_4593_ = _e2901_;
                                                        phi_11591_ = _e2429_;
                                                        if !(_e2839_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2904_ = phi_11591_;
                                                    if _e2904_ {
                                                        break;
                                                    }
                                                    if _e1431_ {
                                                        phi_11746_ = _e2904_;
                                                        phi_5357_ = _e2716_;
                                                        phi_5358_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                        phi_5359_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    } else {
                                                        let _e2905_ = (_e2543_ + 3u);
                                                        let _e2906_ = (_e2905_ < _e128_);
                                                        if _e2906_ {
                                                            if _e2906_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2909_ = l2_taps.member[_e2905_];
                                                            phi_4742_ = _e2909_;
                                                        } else {
                                                            phi_4742_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2911_ = phi_4742_;
                                                        let _e2912_ = (_e2543_ + 4u);
                                                        let _e2913_ = (_e2912_ < _e128_);
                                                        if _e2913_ {
                                                            if _e2913_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2916_ = l2_taps.member[_e2912_];
                                                            phi_4755_ = _e2916_;
                                                        } else {
                                                            phi_4755_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2918_ = phi_4755_;
                                                        let _e2919_ = (_e2543_ + 5u);
                                                        let _e2920_ = (_e2919_ < _e128_);
                                                        if _e2920_ {
                                                            if _e2920_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2923_ = l2_taps.member[_e2919_];
                                                            phi_4768_ = _e2923_;
                                                        } else {
                                                            phi_4768_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2925_ = phi_4768_;
                                                        let _e2926_ = (_e2905_ < _e130_);
                                                        if _e2926_ {
                                                            if _e2926_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2929_ = l4_taps.member[_e2905_];
                                                            phi_4781_ = _e2929_;
                                                        } else {
                                                            phi_4781_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2931_ = phi_4781_;
                                                        let _e2932_ = (_e2912_ < _e130_);
                                                        if _e2932_ {
                                                            if _e2932_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2935_ = l4_taps.member[_e2912_];
                                                            phi_4794_ = _e2935_;
                                                        } else {
                                                            phi_4794_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2937_ = phi_4794_;
                                                        let _e2938_ = (_e2919_ < _e130_);
                                                        if _e2938_ {
                                                            if _e2938_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2941_ = l4_taps.member[_e2919_];
                                                            phi_4807_ = _e2941_;
                                                        } else {
                                                            phi_4807_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2943_ = phi_4807_;
                                                        let _e2944_ = (_e1970_ * _e2540_);
                                                        let _e2945_ = (select(_e2431_, 0f, _e2433_) * _e2540_);
                                                        if _e2639_ {
                                                            let _e3003_ = ((_e2541_ + (_e1525_ - _e1436_)) * _e1447_);
                                                            let _e3004_ = (_e3003_ + 3u);
                                                            let _e3005_ = (_e3004_ < _e128_);
                                                            if _e3005_ {
                                                                if _e3005_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3008_ = l2_taps.member[_e3004_];
                                                                phi_4885_ = _e3008_;
                                                            } else {
                                                                phi_4885_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3010_ = phi_4885_;
                                                            let _e3011_ = (_e3003_ + 4u);
                                                            let _e3012_ = (_e3011_ < _e128_);
                                                            if _e3012_ {
                                                                if _e3012_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3015_ = l2_taps.member[_e3011_];
                                                                phi_4898_ = _e3015_;
                                                            } else {
                                                                phi_4898_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3017_ = phi_4898_;
                                                            let _e3018_ = (_e3003_ + 5u);
                                                            let _e3019_ = (_e3018_ < _e128_);
                                                            if _e3019_ {
                                                                if _e3019_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3022_ = l2_taps.member[_e3018_];
                                                                phi_4911_ = _e3022_;
                                                            } else {
                                                                phi_4911_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3024_ = phi_4911_;
                                                            let _e3025_ = local_19_[0];
                                                            let _e3026_ = local_19_[1];
                                                            let _e3027_ = local_19_[2];
                                                            phi_4965_ = (((((_e3010_.x * _e3025_.x) + (_e3017_.x * _e3026_.x)) + (_e3024_.x * _e3027_.x)) + (((_e3010_.y * _e3025_.y) + (_e3017_.y * _e3026_.y)) + (_e3024_.y * _e3027_.y))) + ((((_e3010_.z * _e3025_.z) + (_e3017_.z * _e3026_.z)) + (_e3024_.z * _e3027_.z)) + (((_e3010_.w * _e3025_.w) + (_e3017_.w * _e3026_.w)) + (_e3024_.w * _e3027_.w))));
                                                        } else {
                                                            phi_4965_ = 0f;
                                                        }
                                                        let _e3076_ = phi_4965_;
                                                        let _e3084_ = bitcast<u32>((_e2510_.x * _e2944_));
                                                        let _e3085_ = (_e3084_ & 2139095040u);
                                                        if (_e3085_ == 2139095040u) {
                                                            phi_4988_ = true;
                                                        } else {
                                                            phi_4988_ = (_e3085_ == 0u);
                                                        }
                                                        let _e3089_ = phi_4988_;
                                                        let _e3092_ = bitcast<u32>((_e2510_.y * _e2944_));
                                                        let _e3093_ = (_e3092_ & 2139095040u);
                                                        if (_e3093_ == 2139095040u) {
                                                            phi_5004_ = true;
                                                        } else {
                                                            phi_5004_ = (_e3093_ == 0u);
                                                        }
                                                        let _e3097_ = phi_5004_;
                                                        let _e3100_ = bitcast<u32>((_e2510_.z * _e2944_));
                                                        let _e3101_ = (_e3100_ & 2139095040u);
                                                        if (_e3101_ == 2139095040u) {
                                                            phi_5020_ = true;
                                                        } else {
                                                            phi_5020_ = (_e3101_ == 0u);
                                                        }
                                                        let _e3105_ = phi_5020_;
                                                        let _e3108_ = bitcast<u32>((_e2510_.w * _e2944_));
                                                        let _e3109_ = (_e3108_ & 2139095040u);
                                                        if (_e3109_ == 2139095040u) {
                                                            phi_5036_ = true;
                                                        } else {
                                                            phi_5036_ = (_e3109_ == 0u);
                                                        }
                                                        let _e3113_ = phi_5036_;
                                                        let _e3117_ = (_e2905_ < _e138_);
                                                        if _e3117_ {
                                                            if _e3117_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2905_] = vec4<f32>(bitcast<f32>(select(_e3084_, 0u, _e3089_)), bitcast<f32>(select(_e3092_, 0u, _e3097_)), bitcast<f32>(select(_e3100_, 0u, _e3105_)), bitcast<f32>(select(_e3108_, 0u, _e3113_)));
                                                        }
                                                        let _e3124_ = bitcast<u32>((_e2517_.x * _e2944_));
                                                        let _e3125_ = (_e3124_ & 2139095040u);
                                                        if (_e3125_ == 2139095040u) {
                                                            phi_5072_ = true;
                                                        } else {
                                                            phi_5072_ = (_e3125_ == 0u);
                                                        }
                                                        let _e3129_ = phi_5072_;
                                                        let _e3132_ = bitcast<u32>((_e2517_.y * _e2944_));
                                                        let _e3133_ = (_e3132_ & 2139095040u);
                                                        if (_e3133_ == 2139095040u) {
                                                            phi_5088_ = true;
                                                        } else {
                                                            phi_5088_ = (_e3133_ == 0u);
                                                        }
                                                        let _e3137_ = phi_5088_;
                                                        let _e3140_ = bitcast<u32>((_e2517_.z * _e2944_));
                                                        let _e3141_ = (_e3140_ & 2139095040u);
                                                        if (_e3141_ == 2139095040u) {
                                                            phi_5104_ = true;
                                                        } else {
                                                            phi_5104_ = (_e3141_ == 0u);
                                                        }
                                                        let _e3145_ = phi_5104_;
                                                        let _e3148_ = bitcast<u32>((_e2517_.w * _e2944_));
                                                        let _e3149_ = (_e3148_ & 2139095040u);
                                                        if (_e3149_ == 2139095040u) {
                                                            phi_5120_ = true;
                                                        } else {
                                                            phi_5120_ = (_e3149_ == 0u);
                                                        }
                                                        let _e3153_ = phi_5120_;
                                                        let _e3157_ = (_e2912_ < _e138_);
                                                        if _e3157_ {
                                                            if _e3157_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2912_] = vec4<f32>(bitcast<f32>(select(_e3124_, 0u, _e3129_)), bitcast<f32>(select(_e3132_, 0u, _e3137_)), bitcast<f32>(select(_e3140_, 0u, _e3145_)), bitcast<f32>(select(_e3148_, 0u, _e3153_)));
                                                        }
                                                        let _e3164_ = bitcast<u32>((_e2524_.x * _e2944_));
                                                        let _e3165_ = (_e3164_ & 2139095040u);
                                                        if (_e3165_ == 2139095040u) {
                                                            phi_5156_ = true;
                                                        } else {
                                                            phi_5156_ = (_e3165_ == 0u);
                                                        }
                                                        let _e3169_ = phi_5156_;
                                                        let _e3172_ = bitcast<u32>((_e2524_.y * _e2944_));
                                                        let _e3173_ = (_e3172_ & 2139095040u);
                                                        if (_e3173_ == 2139095040u) {
                                                            phi_5172_ = true;
                                                        } else {
                                                            phi_5172_ = (_e3173_ == 0u);
                                                        }
                                                        let _e3177_ = phi_5172_;
                                                        let _e3180_ = bitcast<u32>((_e2524_.z * _e2944_));
                                                        let _e3181_ = (_e3180_ & 2139095040u);
                                                        if (_e3181_ == 2139095040u) {
                                                            phi_5188_ = true;
                                                        } else {
                                                            phi_5188_ = (_e3181_ == 0u);
                                                        }
                                                        let _e3185_ = phi_5188_;
                                                        let _e3188_ = bitcast<u32>((_e2524_.w * _e2944_));
                                                        let _e3189_ = (_e3188_ & 2139095040u);
                                                        if (_e3189_ == 2139095040u) {
                                                            phi_5204_ = true;
                                                        } else {
                                                            phi_5204_ = (_e3189_ == 0u);
                                                        }
                                                        let _e3193_ = phi_5204_;
                                                        let _e3197_ = (_e2919_ < _e138_);
                                                        if _e3197_ {
                                                            if _e3197_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2919_] = vec4<f32>(bitcast<f32>(select(_e3164_, 0u, _e3169_)), bitcast<f32>(select(_e3172_, 0u, _e3177_)), bitcast<f32>(select(_e3180_, 0u, _e3185_)), bitcast<f32>(select(_e3188_, 0u, _e3193_)));
                                                        }
                                                        phi_5222_ = 0u;
                                                        loop {
                                                            let _e3201_ = phi_5222_;
                                                            let _e3202_ = (_e3201_ < 3u);
                                                            if _e3202_ {
                                                                if _e3202_ {
                                                                } else {
                                                                    phi_11684_ = true;
                                                                    break;
                                                                }
                                                                let _e3204_ = local_19_[_e3201_];
                                                                let _e3213_ = bitcast<u32>((_e3204_.x * _e2945_));
                                                                let _e3214_ = (_e3213_ & 2139095040u);
                                                                if (_e3214_ == 2139095040u) {
                                                                    phi_5256_ = true;
                                                                } else {
                                                                    phi_5256_ = (_e3214_ == 0u);
                                                                }
                                                                let _e3218_ = phi_5256_;
                                                                let _e3221_ = bitcast<u32>((_e3204_.y * _e2945_));
                                                                let _e3222_ = (_e3221_ & 2139095040u);
                                                                if (_e3222_ == 2139095040u) {
                                                                    phi_5272_ = true;
                                                                } else {
                                                                    phi_5272_ = (_e3222_ == 0u);
                                                                }
                                                                let _e3226_ = phi_5272_;
                                                                let _e3229_ = bitcast<u32>((_e3204_.z * _e2945_));
                                                                let _e3230_ = (_e3229_ & 2139095040u);
                                                                if (_e3230_ == 2139095040u) {
                                                                    phi_5288_ = true;
                                                                } else {
                                                                    phi_5288_ = (_e3230_ == 0u);
                                                                }
                                                                let _e3234_ = phi_5288_;
                                                                let _e3237_ = bitcast<u32>((_e3204_.w * _e2945_));
                                                                let _e3238_ = (_e3237_ & 2139095040u);
                                                                if (_e3238_ == 2139095040u) {
                                                                    phi_5304_ = true;
                                                                } else {
                                                                    phi_5304_ = (_e3238_ == 0u);
                                                                }
                                                                let _e3242_ = phi_5304_;
                                                                let _e3246_ = ((_e2905_ + _e3201_) * 4u);
                                                                let _e3247_ = (_e3246_ < _e136_);
                                                                if _e3247_ {
                                                                    if _e3247_ {
                                                                    } else {
                                                                        phi_11684_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3246_] = bitcast<f32>(select(_e3213_, 0u, _e3218_));
                                                                }
                                                                let _e3250_ = (_e3246_ + 1u);
                                                                let _e3251_ = (_e3250_ < _e136_);
                                                                if _e3251_ {
                                                                    if _e3251_ {
                                                                    } else {
                                                                        phi_11684_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3250_] = bitcast<f32>(select(_e3221_, 0u, _e3226_));
                                                                }
                                                                let _e3254_ = (_e3246_ + 2u);
                                                                let _e3255_ = (_e3254_ < _e136_);
                                                                if _e3255_ {
                                                                    if _e3255_ {
                                                                    } else {
                                                                        phi_11684_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3254_] = bitcast<f32>(select(_e3229_, 0u, _e3234_));
                                                                }
                                                                let _e3258_ = (_e3246_ + 3u);
                                                                let _e3259_ = (_e3258_ < _e136_);
                                                                if _e3259_ {
                                                                    if _e3259_ {
                                                                    } else {
                                                                        phi_11684_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3258_] = bitcast<f32>(select(_e3237_, 0u, _e3242_));
                                                                }
                                                                phi_5223_ = (_e3201_ + 1u);
                                                            } else {
                                                                phi_5223_ = u32();
                                                            }
                                                            let _e3264_ = phi_5223_;
                                                            phi_5222_ = _e3264_;
                                                            phi_11684_ = _e2904_;
                                                            if !(_e3202_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3267_ = phi_11684_;
                                                        if _e3267_ {
                                                            break;
                                                        }
                                                        phi_11746_ = _e3267_;
                                                        phi_5357_ = (_e2716_ + (_e1970_ * (_e3076_ + (((((_e2931_.x * _e2510_.x) + (_e2937_.x * _e2517_.x)) + (_e2943_.x * _e2524_.x)) + (((_e2931_.y * _e2510_.y) + (_e2937_.y * _e2517_.y)) + (_e2943_.y * _e2524_.y))) + ((((_e2931_.z * _e2510_.z) + (_e2937_.z * _e2517_.z)) + (_e2943_.z * _e2524_.z)) + (((_e2931_.w * _e2510_.w) + (_e2937_.w * _e2517_.w)) + (_e2943_.w * _e2524_.w)))))));
                                                        phi_5358_ = array<vec4<f32>, 3>((_e2931_ * _e2944_), (_e2937_ * _e2944_), (_e2943_ * _e2944_));
                                                        phi_5359_ = array<vec4<f32>, 3>((_e2911_ * _e2945_), (_e2918_ * _e2945_), (_e2925_ * _e2945_));
                                                    }
                                                    let _e3269_ = phi_11746_;
                                                    let _e3271_ = phi_5357_;
                                                    let _e3273_ = phi_5358_;
                                                    let _e3275_ = phi_5359_;
                                                    phi_11745_ = _e3269_;
                                                    phi_5360_ = _e3271_;
                                                    phi_5361_ = _e3273_;
                                                    phi_5362_ = _e3275_;
                                                    phi_5363_ = array<vec4<f32>, 3>((_e2569_ * _e2582_), (_e2575_ * _e2582_), (_e2581_ * _e2582_));
                                                    phi_5364_ = array<vec4<f32>, 3>((_e2549_ * _e2583_), (_e2556_ * _e2583_), (_e2563_ * _e2583_));
                                                } else {
                                                    phi_11745_ = _e2429_;
                                                    phi_5360_ = 0f;
                                                    phi_5361_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5362_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5363_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5364_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                }
                                                let _e3277_ = phi_11745_;
                                                let _e3279_ = phi_5360_;
                                                let _e3281_ = phi_5361_;
                                                let _e3283_ = phi_5362_;
                                                let _e3285_ = phi_5363_;
                                                let _e3287_ = phi_5364_;
                                                let _e3293_ = (((_e1446_ * ((_e145_ + 255u) >> bitcast<u32>(8i))) + _e124_.x) * 16u);
                                                let _e3297_ = (_e142_ & 255u);
                                                let _e3298_ = bitcast<u32>(_e3287_[0].x);
                                                let _e3299_ = (_e3298_ & 2139095040u);
                                                if (_e3299_ == 2139095040u) {
                                                    phi_5385_ = true;
                                                } else {
                                                    phi_5385_ = (_e3299_ == 0u);
                                                }
                                                let _e3303_ = phi_5385_;
                                                let _e3306_ = bitcast<u32>(_e3287_[0].y);
                                                let _e3307_ = (_e3306_ & 2139095040u);
                                                if (_e3307_ == 2139095040u) {
                                                    phi_5401_ = true;
                                                } else {
                                                    phi_5401_ = (_e3307_ == 0u);
                                                }
                                                let _e3311_ = phi_5401_;
                                                let _e5576 = subgroupAdd(bitcast<f32>(select(_e3298_, 0u, _e3303_)));
                                                let _e5580 = subgroupAdd(bitcast<f32>(select(_e3306_, 0u, _e3311_)));
                                                let _e3316_ = (_e126_ == 0u);
                                                let _e3319_ = (_e3297_ < 320u);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e5576, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e5580, _e3316_);
                                                workgroupBarrier();
                                                phi_5428_ = 128u;
                                                loop {
                                                    let _e3323_ = phi_5428_;
                                                    let _e3324_ = (_e3323_ > 0u);
                                                    if _e3324_ {
                                                        if (_e3297_ < _e3323_) {
                                                            let _e3326_ = (_e3297_ + _e3323_);
                                                            let _e3327_ = (_e3326_ < 320u);
                                                            if _e3327_ {
                                                            } else {
                                                                phi_11736_ = true;
                                                                break;
                                                            }
                                                            let _e3329_ = buf_l[_e3326_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11736_ = true;
                                                                break;
                                                            }
                                                            let _e3330_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3330_ + _e3329_);
                                                            if _e3327_ {
                                                            } else {
                                                                phi_11736_ = true;
                                                                break;
                                                            }
                                                            let _e3333_ = buf_r[_e3326_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11736_ = true;
                                                                break;
                                                            }
                                                            let _e3334_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3334_ + _e3333_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5429_ = (_e3323_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5429_ = u32();
                                                    }
                                                    let _e3339_ = phi_5429_;
                                                    phi_5428_ = _e3339_;
                                                    phi_11736_ = _e3277_;
                                                    if !(_e3324_) {
                                                        break;
                                                    }
                                                }
                                                let _e3342_ = phi_11736_;
                                                if _e3342_ {
                                                    break;
                                                }
                                                let _e3344_ = buf_l[0];
                                                let _e3345_ = bitcast<u32>(_e3344_);
                                                let _e3346_ = (_e3345_ & 2139095040u);
                                                if (_e3346_ == 2139095040u) {
                                                    phi_5489_ = true;
                                                } else {
                                                    phi_5489_ = (_e3346_ == 0u);
                                                }
                                                let _e3350_ = phi_5489_;
                                                let _e3354_ = buf_r[0];
                                                let _e3355_ = bitcast<u32>(_e3354_);
                                                let _e3356_ = (_e3355_ & 2139095040u);
                                                if (_e3356_ == 2139095040u) {
                                                    phi_5507_ = true;
                                                } else {
                                                    phi_5507_ = (_e3356_ == 0u);
                                                }
                                                let _e3360_ = phi_5507_;
                                                workgroupBarrier();
                                                let _e3365_ = bitcast<u32>(_e3287_[0].z);
                                                let _e3366_ = (_e3365_ & 2139095040u);
                                                if (_e3366_ == 2139095040u) {
                                                    phi_5526_ = true;
                                                } else {
                                                    phi_5526_ = (_e3366_ == 0u);
                                                }
                                                let _e3370_ = phi_5526_;
                                                let _e3373_ = bitcast<u32>(_e3287_[0].w);
                                                let _e3374_ = (_e3373_ & 2139095040u);
                                                if (_e3374_ == 2139095040u) {
                                                    phi_5542_ = true;
                                                } else {
                                                    phi_5542_ = (_e3374_ == 0u);
                                                }
                                                let _e3378_ = phi_5542_;
                                                let _e5679 = subgroupAdd(bitcast<f32>(select(_e3365_, 0u, _e3370_)));
                                                let _e5683 = subgroupAdd(bitcast<f32>(select(_e3373_, 0u, _e3378_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e5679, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e5683, _e3316_);
                                                workgroupBarrier();
                                                phi_5569_ = 128u;
                                                loop {
                                                    let _e3386_ = phi_5569_;
                                                    let _e3387_ = (_e3386_ > 0u);
                                                    if _e3387_ {
                                                        if (_e3297_ < _e3386_) {
                                                            let _e3389_ = (_e3297_ + _e3386_);
                                                            let _e3390_ = (_e3389_ < 320u);
                                                            if _e3390_ {
                                                            } else {
                                                                phi_11747_ = true;
                                                                break;
                                                            }
                                                            let _e3392_ = buf_l[_e3389_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11747_ = true;
                                                                break;
                                                            }
                                                            let _e3393_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3393_ + _e3392_);
                                                            if _e3390_ {
                                                            } else {
                                                                phi_11747_ = true;
                                                                break;
                                                            }
                                                            let _e3396_ = buf_r[_e3389_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11747_ = true;
                                                                break;
                                                            }
                                                            let _e3397_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3397_ + _e3396_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5570_ = (_e3386_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5570_ = u32();
                                                    }
                                                    let _e3402_ = phi_5570_;
                                                    phi_5569_ = _e3402_;
                                                    phi_11747_ = _e3342_;
                                                    if !(_e3387_) {
                                                        break;
                                                    }
                                                }
                                                let _e3405_ = phi_11747_;
                                                if _e3405_ {
                                                    break;
                                                }
                                                let _e3406_ = buf_l[0];
                                                let _e3407_ = bitcast<u32>(_e3406_);
                                                let _e3408_ = (_e3407_ & 2139095040u);
                                                if (_e3408_ == 2139095040u) {
                                                    phi_5630_ = true;
                                                } else {
                                                    phi_5630_ = (_e3408_ == 0u);
                                                }
                                                let _e3412_ = phi_5630_;
                                                let _e3415_ = buf_r[0];
                                                let _e3416_ = bitcast<u32>(_e3415_);
                                                let _e3417_ = (_e3416_ & 2139095040u);
                                                if (_e3417_ == 2139095040u) {
                                                    phi_5648_ = true;
                                                } else {
                                                    phi_5648_ = (_e3417_ == 0u);
                                                }
                                                let _e3421_ = phi_5648_;
                                                workgroupBarrier();
                                                let _e3424_ = (_e142_ == 0u);
                                                if _e3424_ {
                                                    let _e3426_ = (_e3293_ < _e140_);
                                                    if _e3426_ {
                                                        if _e3426_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3293_] = vec4<f32>(bitcast<f32>(select(_e3345_, 0u, _e3350_)), bitcast<f32>(select(_e3355_, 0u, _e3360_)), bitcast<f32>(select(_e3407_, 0u, _e3412_)), bitcast<f32>(select(_e3416_, 0u, _e3421_)));
                                                    }
                                                }
                                                let _e3430_ = (_e3293_ + 1u);
                                                let _e3433_ = bitcast<u32>(_e3287_[1].x);
                                                let _e3434_ = (_e3433_ & 2139095040u);
                                                if (_e3434_ == 2139095040u) {
                                                    phi_5684_ = true;
                                                } else {
                                                    phi_5684_ = (_e3434_ == 0u);
                                                }
                                                let _e3438_ = phi_5684_;
                                                let _e3441_ = bitcast<u32>(_e3287_[1].y);
                                                let _e3442_ = (_e3441_ & 2139095040u);
                                                if (_e3442_ == 2139095040u) {
                                                    phi_5700_ = true;
                                                } else {
                                                    phi_5700_ = (_e3442_ == 0u);
                                                }
                                                let _e3446_ = phi_5700_;
                                                let _e5799 = subgroupAdd(bitcast<f32>(select(_e3433_, 0u, _e3438_)));
                                                let _e5803 = subgroupAdd(bitcast<f32>(select(_e3441_, 0u, _e3446_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e5799, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e5803, _e3316_);
                                                workgroupBarrier();
                                                phi_5727_ = 128u;
                                                loop {
                                                    let _e3454_ = phi_5727_;
                                                    let _e3455_ = (_e3454_ > 0u);
                                                    if _e3455_ {
                                                        if (_e3297_ < _e3454_) {
                                                            let _e3457_ = (_e3297_ + _e3454_);
                                                            let _e3458_ = (_e3457_ < 320u);
                                                            if _e3458_ {
                                                            } else {
                                                                phi_11760_ = true;
                                                                break;
                                                            }
                                                            let _e3460_ = buf_l[_e3457_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11760_ = true;
                                                                break;
                                                            }
                                                            let _e3461_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3461_ + _e3460_);
                                                            if _e3458_ {
                                                            } else {
                                                                phi_11760_ = true;
                                                                break;
                                                            }
                                                            let _e3464_ = buf_r[_e3457_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11760_ = true;
                                                                break;
                                                            }
                                                            let _e3465_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3465_ + _e3464_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5728_ = (_e3454_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5728_ = u32();
                                                    }
                                                    let _e3470_ = phi_5728_;
                                                    phi_5727_ = _e3470_;
                                                    phi_11760_ = _e3405_;
                                                    if !(_e3455_) {
                                                        break;
                                                    }
                                                }
                                                let _e3473_ = phi_11760_;
                                                if _e3473_ {
                                                    break;
                                                }
                                                let _e3474_ = buf_l[0];
                                                let _e3475_ = bitcast<u32>(_e3474_);
                                                let _e3476_ = (_e3475_ & 2139095040u);
                                                if (_e3476_ == 2139095040u) {
                                                    phi_5788_ = true;
                                                } else {
                                                    phi_5788_ = (_e3476_ == 0u);
                                                }
                                                let _e3480_ = phi_5788_;
                                                let _e3483_ = buf_r[0];
                                                let _e3484_ = bitcast<u32>(_e3483_);
                                                let _e3485_ = (_e3484_ & 2139095040u);
                                                if (_e3485_ == 2139095040u) {
                                                    phi_5806_ = true;
                                                } else {
                                                    phi_5806_ = (_e3485_ == 0u);
                                                }
                                                let _e3489_ = phi_5806_;
                                                workgroupBarrier();
                                                let _e3494_ = bitcast<u32>(_e3287_[1].z);
                                                let _e3495_ = (_e3494_ & 2139095040u);
                                                if (_e3495_ == 2139095040u) {
                                                    phi_5825_ = true;
                                                } else {
                                                    phi_5825_ = (_e3495_ == 0u);
                                                }
                                                let _e3499_ = phi_5825_;
                                                let _e3502_ = bitcast<u32>(_e3287_[1].w);
                                                let _e3503_ = (_e3502_ & 2139095040u);
                                                if (_e3503_ == 2139095040u) {
                                                    phi_5841_ = true;
                                                } else {
                                                    phi_5841_ = (_e3503_ == 0u);
                                                }
                                                let _e3507_ = phi_5841_;
                                                let _e5898 = subgroupAdd(bitcast<f32>(select(_e3494_, 0u, _e3499_)));
                                                let _e5902 = subgroupAdd(bitcast<f32>(select(_e3502_, 0u, _e3507_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e5898, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e5902, _e3316_);
                                                workgroupBarrier();
                                                phi_5868_ = 128u;
                                                loop {
                                                    let _e3515_ = phi_5868_;
                                                    let _e3516_ = (_e3515_ > 0u);
                                                    if _e3516_ {
                                                        if (_e3297_ < _e3515_) {
                                                            let _e3518_ = (_e3297_ + _e3515_);
                                                            let _e3519_ = (_e3518_ < 320u);
                                                            if _e3519_ {
                                                            } else {
                                                                phi_11775_ = true;
                                                                break;
                                                            }
                                                            let _e3521_ = buf_l[_e3518_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11775_ = true;
                                                                break;
                                                            }
                                                            let _e3522_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3522_ + _e3521_);
                                                            if _e3519_ {
                                                            } else {
                                                                phi_11775_ = true;
                                                                break;
                                                            }
                                                            let _e3525_ = buf_r[_e3518_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11775_ = true;
                                                                break;
                                                            }
                                                            let _e3526_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3526_ + _e3525_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5869_ = (_e3515_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5869_ = u32();
                                                    }
                                                    let _e3531_ = phi_5869_;
                                                    phi_5868_ = _e3531_;
                                                    phi_11775_ = _e3473_;
                                                    if !(_e3516_) {
                                                        break;
                                                    }
                                                }
                                                let _e3534_ = phi_11775_;
                                                if _e3534_ {
                                                    break;
                                                }
                                                let _e3535_ = buf_l[0];
                                                let _e3536_ = bitcast<u32>(_e3535_);
                                                let _e3537_ = (_e3536_ & 2139095040u);
                                                if (_e3537_ == 2139095040u) {
                                                    phi_5929_ = true;
                                                } else {
                                                    phi_5929_ = (_e3537_ == 0u);
                                                }
                                                let _e3541_ = phi_5929_;
                                                let _e3544_ = buf_r[0];
                                                let _e3545_ = bitcast<u32>(_e3544_);
                                                let _e3546_ = (_e3545_ & 2139095040u);
                                                if (_e3546_ == 2139095040u) {
                                                    phi_5947_ = true;
                                                } else {
                                                    phi_5947_ = (_e3546_ == 0u);
                                                }
                                                let _e3550_ = phi_5947_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e3554_ = (_e3430_ < _e140_);
                                                    if _e3554_ {
                                                        if _e3554_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3430_] = vec4<f32>(bitcast<f32>(select(_e3475_, 0u, _e3480_)), bitcast<f32>(select(_e3484_, 0u, _e3489_)), bitcast<f32>(select(_e3536_, 0u, _e3541_)), bitcast<f32>(select(_e3545_, 0u, _e3550_)));
                                                    }
                                                }
                                                let _e3558_ = (_e3293_ + 2u);
                                                let _e3561_ = bitcast<u32>(_e3287_[2].x);
                                                let _e3562_ = (_e3561_ & 2139095040u);
                                                if (_e3562_ == 2139095040u) {
                                                    phi_5983_ = true;
                                                } else {
                                                    phi_5983_ = (_e3562_ == 0u);
                                                }
                                                let _e3566_ = phi_5983_;
                                                let _e3569_ = bitcast<u32>(_e3287_[2].y);
                                                let _e3570_ = (_e3569_ & 2139095040u);
                                                if (_e3570_ == 2139095040u) {
                                                    phi_5999_ = true;
                                                } else {
                                                    phi_5999_ = (_e3570_ == 0u);
                                                }
                                                let _e3574_ = phi_5999_;
                                                let _e6016 = subgroupAdd(bitcast<f32>(select(_e3561_, 0u, _e3566_)));
                                                let _e6020 = subgroupAdd(bitcast<f32>(select(_e3569_, 0u, _e3574_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6016, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6020, _e3316_);
                                                workgroupBarrier();
                                                phi_6026_ = 128u;
                                                loop {
                                                    let _e3582_ = phi_6026_;
                                                    let _e3583_ = (_e3582_ > 0u);
                                                    if _e3583_ {
                                                        if (_e3297_ < _e3582_) {
                                                            let _e3585_ = (_e3297_ + _e3582_);
                                                            let _e3586_ = (_e3585_ < 320u);
                                                            if _e3586_ {
                                                            } else {
                                                                phi_11788_ = true;
                                                                break;
                                                            }
                                                            let _e3588_ = buf_l[_e3585_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11788_ = true;
                                                                break;
                                                            }
                                                            let _e3589_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3589_ + _e3588_);
                                                            if _e3586_ {
                                                            } else {
                                                                phi_11788_ = true;
                                                                break;
                                                            }
                                                            let _e3592_ = buf_r[_e3585_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11788_ = true;
                                                                break;
                                                            }
                                                            let _e3593_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3593_ + _e3592_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6027_ = (_e3582_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6027_ = u32();
                                                    }
                                                    let _e3598_ = phi_6027_;
                                                    phi_6026_ = _e3598_;
                                                    phi_11788_ = _e3534_;
                                                    if !(_e3583_) {
                                                        break;
                                                    }
                                                }
                                                let _e3601_ = phi_11788_;
                                                if _e3601_ {
                                                    break;
                                                }
                                                let _e3602_ = buf_l[0];
                                                let _e3603_ = bitcast<u32>(_e3602_);
                                                let _e3604_ = (_e3603_ & 2139095040u);
                                                if (_e3604_ == 2139095040u) {
                                                    phi_6087_ = true;
                                                } else {
                                                    phi_6087_ = (_e3604_ == 0u);
                                                }
                                                let _e3608_ = phi_6087_;
                                                let _e3611_ = buf_r[0];
                                                let _e3612_ = bitcast<u32>(_e3611_);
                                                let _e3613_ = (_e3612_ & 2139095040u);
                                                if (_e3613_ == 2139095040u) {
                                                    phi_6105_ = true;
                                                } else {
                                                    phi_6105_ = (_e3613_ == 0u);
                                                }
                                                let _e3617_ = phi_6105_;
                                                workgroupBarrier();
                                                let _e3622_ = bitcast<u32>(_e3287_[2].z);
                                                let _e3623_ = (_e3622_ & 2139095040u);
                                                if (_e3623_ == 2139095040u) {
                                                    phi_6124_ = true;
                                                } else {
                                                    phi_6124_ = (_e3623_ == 0u);
                                                }
                                                let _e3627_ = phi_6124_;
                                                let _e3630_ = bitcast<u32>(_e3287_[2].w);
                                                let _e3631_ = (_e3630_ & 2139095040u);
                                                if (_e3631_ == 2139095040u) {
                                                    phi_6140_ = true;
                                                } else {
                                                    phi_6140_ = (_e3631_ == 0u);
                                                }
                                                let _e3635_ = phi_6140_;
                                                let _e6115 = subgroupAdd(bitcast<f32>(select(_e3622_, 0u, _e3627_)));
                                                let _e6119 = subgroupAdd(bitcast<f32>(select(_e3630_, 0u, _e3635_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6115, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6119, _e3316_);
                                                workgroupBarrier();
                                                phi_6167_ = 128u;
                                                loop {
                                                    let _e3643_ = phi_6167_;
                                                    let _e3644_ = (_e3643_ > 0u);
                                                    if _e3644_ {
                                                        if (_e3297_ < _e3643_) {
                                                            let _e3646_ = (_e3297_ + _e3643_);
                                                            let _e3647_ = (_e3646_ < 320u);
                                                            if _e3647_ {
                                                            } else {
                                                                phi_11803_ = true;
                                                                break;
                                                            }
                                                            let _e3649_ = buf_l[_e3646_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11803_ = true;
                                                                break;
                                                            }
                                                            let _e3650_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3650_ + _e3649_);
                                                            if _e3647_ {
                                                            } else {
                                                                phi_11803_ = true;
                                                                break;
                                                            }
                                                            let _e3653_ = buf_r[_e3646_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11803_ = true;
                                                                break;
                                                            }
                                                            let _e3654_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3654_ + _e3653_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6168_ = (_e3643_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6168_ = u32();
                                                    }
                                                    let _e3659_ = phi_6168_;
                                                    phi_6167_ = _e3659_;
                                                    phi_11803_ = _e3601_;
                                                    if !(_e3644_) {
                                                        break;
                                                    }
                                                }
                                                let _e3662_ = phi_11803_;
                                                if _e3662_ {
                                                    break;
                                                }
                                                let _e3663_ = buf_l[0];
                                                let _e3664_ = bitcast<u32>(_e3663_);
                                                let _e3665_ = (_e3664_ & 2139095040u);
                                                if (_e3665_ == 2139095040u) {
                                                    phi_6228_ = true;
                                                } else {
                                                    phi_6228_ = (_e3665_ == 0u);
                                                }
                                                let _e3669_ = phi_6228_;
                                                let _e3672_ = buf_r[0];
                                                let _e3673_ = bitcast<u32>(_e3672_);
                                                let _e3674_ = (_e3673_ & 2139095040u);
                                                if (_e3674_ == 2139095040u) {
                                                    phi_6246_ = true;
                                                } else {
                                                    phi_6246_ = (_e3674_ == 0u);
                                                }
                                                let _e3678_ = phi_6246_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e3682_ = (_e3558_ < _e140_);
                                                    if _e3682_ {
                                                        if _e3682_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3558_] = vec4<f32>(bitcast<f32>(select(_e3603_, 0u, _e3608_)), bitcast<f32>(select(_e3612_, 0u, _e3617_)), bitcast<f32>(select(_e3664_, 0u, _e3669_)), bitcast<f32>(select(_e3673_, 0u, _e3678_)));
                                                    }
                                                }
                                                let _e3686_ = (_e3293_ + 3u);
                                                let _e3689_ = bitcast<u32>(_e3285_[0].x);
                                                let _e3690_ = (_e3689_ & 2139095040u);
                                                if (_e3690_ == 2139095040u) {
                                                    phi_6282_ = true;
                                                } else {
                                                    phi_6282_ = (_e3690_ == 0u);
                                                }
                                                let _e3694_ = phi_6282_;
                                                let _e3697_ = bitcast<u32>(_e3285_[0].y);
                                                let _e3698_ = (_e3697_ & 2139095040u);
                                                if (_e3698_ == 2139095040u) {
                                                    phi_6298_ = true;
                                                } else {
                                                    phi_6298_ = (_e3698_ == 0u);
                                                }
                                                let _e3702_ = phi_6298_;
                                                let _e6233 = subgroupAdd(bitcast<f32>(select(_e3689_, 0u, _e3694_)));
                                                let _e6237 = subgroupAdd(bitcast<f32>(select(_e3697_, 0u, _e3702_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6233, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6237, _e3316_);
                                                workgroupBarrier();
                                                phi_6325_ = 128u;
                                                loop {
                                                    let _e3710_ = phi_6325_;
                                                    let _e3711_ = (_e3710_ > 0u);
                                                    if _e3711_ {
                                                        if (_e3297_ < _e3710_) {
                                                            let _e3713_ = (_e3297_ + _e3710_);
                                                            let _e3714_ = (_e3713_ < 320u);
                                                            if _e3714_ {
                                                            } else {
                                                                phi_11816_ = true;
                                                                break;
                                                            }
                                                            let _e3716_ = buf_l[_e3713_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11816_ = true;
                                                                break;
                                                            }
                                                            let _e3717_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3717_ + _e3716_);
                                                            if _e3714_ {
                                                            } else {
                                                                phi_11816_ = true;
                                                                break;
                                                            }
                                                            let _e3720_ = buf_r[_e3713_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11816_ = true;
                                                                break;
                                                            }
                                                            let _e3721_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3721_ + _e3720_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6326_ = (_e3710_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6326_ = u32();
                                                    }
                                                    let _e3726_ = phi_6326_;
                                                    phi_6325_ = _e3726_;
                                                    phi_11816_ = _e3662_;
                                                    if !(_e3711_) {
                                                        break;
                                                    }
                                                }
                                                let _e3729_ = phi_11816_;
                                                if _e3729_ {
                                                    break;
                                                }
                                                let _e3730_ = buf_l[0];
                                                let _e3731_ = bitcast<u32>(_e3730_);
                                                let _e3732_ = (_e3731_ & 2139095040u);
                                                if (_e3732_ == 2139095040u) {
                                                    phi_6386_ = true;
                                                } else {
                                                    phi_6386_ = (_e3732_ == 0u);
                                                }
                                                let _e3736_ = phi_6386_;
                                                let _e3739_ = buf_r[0];
                                                let _e3740_ = bitcast<u32>(_e3739_);
                                                let _e3741_ = (_e3740_ & 2139095040u);
                                                if (_e3741_ == 2139095040u) {
                                                    phi_6404_ = true;
                                                } else {
                                                    phi_6404_ = (_e3741_ == 0u);
                                                }
                                                let _e3745_ = phi_6404_;
                                                workgroupBarrier();
                                                let _e3750_ = bitcast<u32>(_e3285_[0].z);
                                                let _e3751_ = (_e3750_ & 2139095040u);
                                                if (_e3751_ == 2139095040u) {
                                                    phi_6423_ = true;
                                                } else {
                                                    phi_6423_ = (_e3751_ == 0u);
                                                }
                                                let _e3755_ = phi_6423_;
                                                let _e3758_ = bitcast<u32>(_e3285_[0].w);
                                                let _e3759_ = (_e3758_ & 2139095040u);
                                                if (_e3759_ == 2139095040u) {
                                                    phi_6439_ = true;
                                                } else {
                                                    phi_6439_ = (_e3759_ == 0u);
                                                }
                                                let _e3763_ = phi_6439_;
                                                let _e6332 = subgroupAdd(bitcast<f32>(select(_e3750_, 0u, _e3755_)));
                                                let _e6336 = subgroupAdd(bitcast<f32>(select(_e3758_, 0u, _e3763_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6332, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6336, _e3316_);
                                                workgroupBarrier();
                                                phi_6466_ = 128u;
                                                loop {
                                                    let _e3771_ = phi_6466_;
                                                    let _e3772_ = (_e3771_ > 0u);
                                                    if _e3772_ {
                                                        if (_e3297_ < _e3771_) {
                                                            let _e3774_ = (_e3297_ + _e3771_);
                                                            let _e3775_ = (_e3774_ < 320u);
                                                            if _e3775_ {
                                                            } else {
                                                                phi_11831_ = true;
                                                                break;
                                                            }
                                                            let _e3777_ = buf_l[_e3774_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11831_ = true;
                                                                break;
                                                            }
                                                            let _e3778_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3778_ + _e3777_);
                                                            if _e3775_ {
                                                            } else {
                                                                phi_11831_ = true;
                                                                break;
                                                            }
                                                            let _e3781_ = buf_r[_e3774_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11831_ = true;
                                                                break;
                                                            }
                                                            let _e3782_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3782_ + _e3781_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6467_ = (_e3771_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6467_ = u32();
                                                    }
                                                    let _e3787_ = phi_6467_;
                                                    phi_6466_ = _e3787_;
                                                    phi_11831_ = _e3729_;
                                                    if !(_e3772_) {
                                                        break;
                                                    }
                                                }
                                                let _e3790_ = phi_11831_;
                                                if _e3790_ {
                                                    break;
                                                }
                                                let _e3791_ = buf_l[0];
                                                let _e3792_ = bitcast<u32>(_e3791_);
                                                let _e3793_ = (_e3792_ & 2139095040u);
                                                if (_e3793_ == 2139095040u) {
                                                    phi_6527_ = true;
                                                } else {
                                                    phi_6527_ = (_e3793_ == 0u);
                                                }
                                                let _e3797_ = phi_6527_;
                                                let _e3800_ = buf_r[0];
                                                let _e3801_ = bitcast<u32>(_e3800_);
                                                let _e3802_ = (_e3801_ & 2139095040u);
                                                if (_e3802_ == 2139095040u) {
                                                    phi_6545_ = true;
                                                } else {
                                                    phi_6545_ = (_e3802_ == 0u);
                                                }
                                                let _e3806_ = phi_6545_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e3810_ = (_e3686_ < _e140_);
                                                    if _e3810_ {
                                                        if _e3810_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3686_] = vec4<f32>(bitcast<f32>(select(_e3731_, 0u, _e3736_)), bitcast<f32>(select(_e3740_, 0u, _e3745_)), bitcast<f32>(select(_e3792_, 0u, _e3797_)), bitcast<f32>(select(_e3801_, 0u, _e3806_)));
                                                    }
                                                }
                                                let _e3814_ = (_e3293_ + 4u);
                                                let _e3817_ = bitcast<u32>(_e3285_[1].x);
                                                let _e3818_ = (_e3817_ & 2139095040u);
                                                if (_e3818_ == 2139095040u) {
                                                    phi_6581_ = true;
                                                } else {
                                                    phi_6581_ = (_e3818_ == 0u);
                                                }
                                                let _e3822_ = phi_6581_;
                                                let _e3825_ = bitcast<u32>(_e3285_[1].y);
                                                let _e3826_ = (_e3825_ & 2139095040u);
                                                if (_e3826_ == 2139095040u) {
                                                    phi_6597_ = true;
                                                } else {
                                                    phi_6597_ = (_e3826_ == 0u);
                                                }
                                                let _e3830_ = phi_6597_;
                                                let _e6450 = subgroupAdd(bitcast<f32>(select(_e3817_, 0u, _e3822_)));
                                                let _e6454 = subgroupAdd(bitcast<f32>(select(_e3825_, 0u, _e3830_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6450, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6454, _e3316_);
                                                workgroupBarrier();
                                                phi_6624_ = 128u;
                                                loop {
                                                    let _e3838_ = phi_6624_;
                                                    let _e3839_ = (_e3838_ > 0u);
                                                    if _e3839_ {
                                                        if (_e3297_ < _e3838_) {
                                                            let _e3841_ = (_e3297_ + _e3838_);
                                                            let _e3842_ = (_e3841_ < 320u);
                                                            if _e3842_ {
                                                            } else {
                                                                phi_11844_ = true;
                                                                break;
                                                            }
                                                            let _e3844_ = buf_l[_e3841_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11844_ = true;
                                                                break;
                                                            }
                                                            let _e3845_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3845_ + _e3844_);
                                                            if _e3842_ {
                                                            } else {
                                                                phi_11844_ = true;
                                                                break;
                                                            }
                                                            let _e3848_ = buf_r[_e3841_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11844_ = true;
                                                                break;
                                                            }
                                                            let _e3849_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3849_ + _e3848_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6625_ = (_e3838_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6625_ = u32();
                                                    }
                                                    let _e3854_ = phi_6625_;
                                                    phi_6624_ = _e3854_;
                                                    phi_11844_ = _e3790_;
                                                    if !(_e3839_) {
                                                        break;
                                                    }
                                                }
                                                let _e3857_ = phi_11844_;
                                                if _e3857_ {
                                                    break;
                                                }
                                                let _e3858_ = buf_l[0];
                                                let _e3859_ = bitcast<u32>(_e3858_);
                                                let _e3860_ = (_e3859_ & 2139095040u);
                                                if (_e3860_ == 2139095040u) {
                                                    phi_6685_ = true;
                                                } else {
                                                    phi_6685_ = (_e3860_ == 0u);
                                                }
                                                let _e3864_ = phi_6685_;
                                                let _e3867_ = buf_r[0];
                                                let _e3868_ = bitcast<u32>(_e3867_);
                                                let _e3869_ = (_e3868_ & 2139095040u);
                                                if (_e3869_ == 2139095040u) {
                                                    phi_6703_ = true;
                                                } else {
                                                    phi_6703_ = (_e3869_ == 0u);
                                                }
                                                let _e3873_ = phi_6703_;
                                                workgroupBarrier();
                                                let _e3878_ = bitcast<u32>(_e3285_[1].z);
                                                let _e3879_ = (_e3878_ & 2139095040u);
                                                if (_e3879_ == 2139095040u) {
                                                    phi_6722_ = true;
                                                } else {
                                                    phi_6722_ = (_e3879_ == 0u);
                                                }
                                                let _e3883_ = phi_6722_;
                                                let _e3886_ = bitcast<u32>(_e3285_[1].w);
                                                let _e3887_ = (_e3886_ & 2139095040u);
                                                if (_e3887_ == 2139095040u) {
                                                    phi_6738_ = true;
                                                } else {
                                                    phi_6738_ = (_e3887_ == 0u);
                                                }
                                                let _e3891_ = phi_6738_;
                                                let _e6549 = subgroupAdd(bitcast<f32>(select(_e3878_, 0u, _e3883_)));
                                                let _e6553 = subgroupAdd(bitcast<f32>(select(_e3886_, 0u, _e3891_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6549, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6553, _e3316_);
                                                workgroupBarrier();
                                                phi_6765_ = 128u;
                                                loop {
                                                    let _e3899_ = phi_6765_;
                                                    let _e3900_ = (_e3899_ > 0u);
                                                    if _e3900_ {
                                                        if (_e3297_ < _e3899_) {
                                                            let _e3902_ = (_e3297_ + _e3899_);
                                                            let _e3903_ = (_e3902_ < 320u);
                                                            if _e3903_ {
                                                            } else {
                                                                phi_11859_ = true;
                                                                break;
                                                            }
                                                            let _e3905_ = buf_l[_e3902_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11859_ = true;
                                                                break;
                                                            }
                                                            let _e3906_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3906_ + _e3905_);
                                                            if _e3903_ {
                                                            } else {
                                                                phi_11859_ = true;
                                                                break;
                                                            }
                                                            let _e3909_ = buf_r[_e3902_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11859_ = true;
                                                                break;
                                                            }
                                                            let _e3910_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3910_ + _e3909_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6766_ = (_e3899_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6766_ = u32();
                                                    }
                                                    let _e3915_ = phi_6766_;
                                                    phi_6765_ = _e3915_;
                                                    phi_11859_ = _e3857_;
                                                    if !(_e3900_) {
                                                        break;
                                                    }
                                                }
                                                let _e3918_ = phi_11859_;
                                                if _e3918_ {
                                                    break;
                                                }
                                                let _e3919_ = buf_l[0];
                                                let _e3920_ = bitcast<u32>(_e3919_);
                                                let _e3921_ = (_e3920_ & 2139095040u);
                                                if (_e3921_ == 2139095040u) {
                                                    phi_6826_ = true;
                                                } else {
                                                    phi_6826_ = (_e3921_ == 0u);
                                                }
                                                let _e3925_ = phi_6826_;
                                                let _e3928_ = buf_r[0];
                                                let _e3929_ = bitcast<u32>(_e3928_);
                                                let _e3930_ = (_e3929_ & 2139095040u);
                                                if (_e3930_ == 2139095040u) {
                                                    phi_6844_ = true;
                                                } else {
                                                    phi_6844_ = (_e3930_ == 0u);
                                                }
                                                let _e3934_ = phi_6844_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e3938_ = (_e3814_ < _e140_);
                                                    if _e3938_ {
                                                        if _e3938_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3814_] = vec4<f32>(bitcast<f32>(select(_e3859_, 0u, _e3864_)), bitcast<f32>(select(_e3868_, 0u, _e3873_)), bitcast<f32>(select(_e3920_, 0u, _e3925_)), bitcast<f32>(select(_e3929_, 0u, _e3934_)));
                                                    }
                                                }
                                                let _e3942_ = (_e3293_ + 5u);
                                                let _e3945_ = bitcast<u32>(_e3285_[2].x);
                                                let _e3946_ = (_e3945_ & 2139095040u);
                                                if (_e3946_ == 2139095040u) {
                                                    phi_6880_ = true;
                                                } else {
                                                    phi_6880_ = (_e3946_ == 0u);
                                                }
                                                let _e3950_ = phi_6880_;
                                                let _e3953_ = bitcast<u32>(_e3285_[2].y);
                                                let _e3954_ = (_e3953_ & 2139095040u);
                                                if (_e3954_ == 2139095040u) {
                                                    phi_6896_ = true;
                                                } else {
                                                    phi_6896_ = (_e3954_ == 0u);
                                                }
                                                let _e3958_ = phi_6896_;
                                                let _e6667 = subgroupAdd(bitcast<f32>(select(_e3945_, 0u, _e3950_)));
                                                let _e6671 = subgroupAdd(bitcast<f32>(select(_e3953_, 0u, _e3958_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6667, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6671, _e3316_);
                                                workgroupBarrier();
                                                phi_6923_ = 128u;
                                                loop {
                                                    let _e3966_ = phi_6923_;
                                                    let _e3967_ = (_e3966_ > 0u);
                                                    if _e3967_ {
                                                        if (_e3297_ < _e3966_) {
                                                            let _e3969_ = (_e3297_ + _e3966_);
                                                            let _e3970_ = (_e3969_ < 320u);
                                                            if _e3970_ {
                                                            } else {
                                                                phi_11872_ = true;
                                                                break;
                                                            }
                                                            let _e3972_ = buf_l[_e3969_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11872_ = true;
                                                                break;
                                                            }
                                                            let _e3973_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e3973_ + _e3972_);
                                                            if _e3970_ {
                                                            } else {
                                                                phi_11872_ = true;
                                                                break;
                                                            }
                                                            let _e3976_ = buf_r[_e3969_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11872_ = true;
                                                                break;
                                                            }
                                                            let _e3977_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e3977_ + _e3976_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6924_ = (_e3966_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6924_ = u32();
                                                    }
                                                    let _e3982_ = phi_6924_;
                                                    phi_6923_ = _e3982_;
                                                    phi_11872_ = _e3918_;
                                                    if !(_e3967_) {
                                                        break;
                                                    }
                                                }
                                                let _e3985_ = phi_11872_;
                                                if _e3985_ {
                                                    break;
                                                }
                                                let _e3986_ = buf_l[0];
                                                let _e3987_ = bitcast<u32>(_e3986_);
                                                let _e3988_ = (_e3987_ & 2139095040u);
                                                if (_e3988_ == 2139095040u) {
                                                    phi_6984_ = true;
                                                } else {
                                                    phi_6984_ = (_e3988_ == 0u);
                                                }
                                                let _e3992_ = phi_6984_;
                                                let _e3995_ = buf_r[0];
                                                let _e3996_ = bitcast<u32>(_e3995_);
                                                let _e3997_ = (_e3996_ & 2139095040u);
                                                if (_e3997_ == 2139095040u) {
                                                    phi_7002_ = true;
                                                } else {
                                                    phi_7002_ = (_e3997_ == 0u);
                                                }
                                                let _e4001_ = phi_7002_;
                                                workgroupBarrier();
                                                let _e4006_ = bitcast<u32>(_e3285_[2].z);
                                                let _e4007_ = (_e4006_ & 2139095040u);
                                                if (_e4007_ == 2139095040u) {
                                                    phi_7021_ = true;
                                                } else {
                                                    phi_7021_ = (_e4007_ == 0u);
                                                }
                                                let _e4011_ = phi_7021_;
                                                let _e4014_ = bitcast<u32>(_e3285_[2].w);
                                                let _e4015_ = (_e4014_ & 2139095040u);
                                                if (_e4015_ == 2139095040u) {
                                                    phi_7037_ = true;
                                                } else {
                                                    phi_7037_ = (_e4015_ == 0u);
                                                }
                                                let _e4019_ = phi_7037_;
                                                let _e6766 = subgroupAdd(bitcast<f32>(select(_e4006_, 0u, _e4011_)));
                                                let _e6770 = subgroupAdd(bitcast<f32>(select(_e4014_, 0u, _e4019_)));
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e6766, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e6770, _e3316_);
                                                workgroupBarrier();
                                                phi_7064_ = 128u;
                                                loop {
                                                    let _e4027_ = phi_7064_;
                                                    let _e4028_ = (_e4027_ > 0u);
                                                    if _e4028_ {
                                                        if (_e3297_ < _e4027_) {
                                                            let _e4030_ = (_e3297_ + _e4027_);
                                                            let _e4031_ = (_e4030_ < 320u);
                                                            if _e4031_ {
                                                            } else {
                                                                phi_11887_ = true;
                                                                break;
                                                            }
                                                            let _e4033_ = buf_l[_e4030_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11887_ = true;
                                                                break;
                                                            }
                                                            let _e4034_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e4034_ + _e4033_);
                                                            if _e4031_ {
                                                            } else {
                                                                phi_11887_ = true;
                                                                break;
                                                            }
                                                            let _e4037_ = buf_r[_e4030_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_11887_ = true;
                                                                break;
                                                            }
                                                            let _e4038_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e4038_ + _e4037_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_7065_ = (_e4027_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_7065_ = u32();
                                                    }
                                                    let _e4043_ = phi_7065_;
                                                    phi_7064_ = _e4043_;
                                                    phi_11887_ = _e3985_;
                                                    if !(_e4028_) {
                                                        break;
                                                    }
                                                }
                                                let _e4046_ = phi_11887_;
                                                if _e4046_ {
                                                    break;
                                                }
                                                let _e4047_ = buf_l[0];
                                                let _e4048_ = bitcast<u32>(_e4047_);
                                                let _e4049_ = (_e4048_ & 2139095040u);
                                                if (_e4049_ == 2139095040u) {
                                                    phi_7125_ = true;
                                                } else {
                                                    phi_7125_ = (_e4049_ == 0u);
                                                }
                                                let _e4053_ = phi_7125_;
                                                let _e4056_ = buf_r[0];
                                                let _e4057_ = bitcast<u32>(_e4056_);
                                                let _e4058_ = (_e4057_ & 2139095040u);
                                                if (_e4058_ == 2139095040u) {
                                                    phi_7143_ = true;
                                                } else {
                                                    phi_7143_ = (_e4058_ == 0u);
                                                }
                                                let _e4062_ = phi_7143_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e4066_ = (_e3942_ < _e140_);
                                                    if _e4066_ {
                                                        if _e4066_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3942_] = vec4<f32>(bitcast<f32>(select(_e3987_, 0u, _e3992_)), bitcast<f32>(select(_e3996_, 0u, _e4001_)), bitcast<f32>(select(_e4048_, 0u, _e4053_)), bitcast<f32>(select(_e4057_, 0u, _e4062_)));
                                                    }
                                                }
                                                if _e1431_ {
                                                    phi_12077_ = _e4046_;
                                                } else {
                                                    let _e4070_ = (_e3293_ + 6u);
                                                    let _e4073_ = bitcast<u32>(_e3283_[0].x);
                                                    let _e4074_ = (_e4073_ & 2139095040u);
                                                    if (_e4074_ == 2139095040u) {
                                                        phi_7182_ = true;
                                                    } else {
                                                        phi_7182_ = (_e4074_ == 0u);
                                                    }
                                                    let _e4078_ = phi_7182_;
                                                    let _e4081_ = bitcast<u32>(_e3283_[0].y);
                                                    let _e4082_ = (_e4081_ & 2139095040u);
                                                    if (_e4082_ == 2139095040u) {
                                                        phi_7198_ = true;
                                                    } else {
                                                        phi_7198_ = (_e4082_ == 0u);
                                                    }
                                                    let _e4086_ = phi_7198_;
                                                    let _e6884 = subgroupAdd(bitcast<f32>(select(_e4073_, 0u, _e4078_)));
                                                    let _e6888 = subgroupAdd(bitcast<f32>(select(_e4081_, 0u, _e4086_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e6884, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e6888, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7225_ = 128u;
                                                    loop {
                                                        let _e4094_ = phi_7225_;
                                                        let _e4095_ = (_e4094_ > 0u);
                                                        if _e4095_ {
                                                            if (_e3297_ < _e4094_) {
                                                                let _e4097_ = (_e3297_ + _e4094_);
                                                                let _e4098_ = (_e4097_ < 320u);
                                                                if _e4098_ {
                                                                } else {
                                                                    phi_11900_ = true;
                                                                    break;
                                                                }
                                                                let _e4100_ = buf_l[_e4097_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11900_ = true;
                                                                    break;
                                                                }
                                                                let _e4101_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4101_ + _e4100_);
                                                                if _e4098_ {
                                                                } else {
                                                                    phi_11900_ = true;
                                                                    break;
                                                                }
                                                                let _e4104_ = buf_r[_e4097_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11900_ = true;
                                                                    break;
                                                                }
                                                                let _e4105_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4105_ + _e4104_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7226_ = (_e4094_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7226_ = u32();
                                                        }
                                                        let _e4110_ = phi_7226_;
                                                        phi_7225_ = _e4110_;
                                                        phi_11900_ = _e4046_;
                                                        if !(_e4095_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4113_ = phi_11900_;
                                                    if _e4113_ {
                                                        break;
                                                    }
                                                    let _e4114_ = buf_l[0];
                                                    let _e4115_ = bitcast<u32>(_e4114_);
                                                    let _e4116_ = (_e4115_ & 2139095040u);
                                                    if (_e4116_ == 2139095040u) {
                                                        phi_7286_ = true;
                                                    } else {
                                                        phi_7286_ = (_e4116_ == 0u);
                                                    }
                                                    let _e4120_ = phi_7286_;
                                                    let _e4123_ = buf_r[0];
                                                    let _e4124_ = bitcast<u32>(_e4123_);
                                                    let _e4125_ = (_e4124_ & 2139095040u);
                                                    if (_e4125_ == 2139095040u) {
                                                        phi_7304_ = true;
                                                    } else {
                                                        phi_7304_ = (_e4125_ == 0u);
                                                    }
                                                    let _e4129_ = phi_7304_;
                                                    workgroupBarrier();
                                                    let _e4134_ = bitcast<u32>(_e3283_[0].z);
                                                    let _e4135_ = (_e4134_ & 2139095040u);
                                                    if (_e4135_ == 2139095040u) {
                                                        phi_7323_ = true;
                                                    } else {
                                                        phi_7323_ = (_e4135_ == 0u);
                                                    }
                                                    let _e4139_ = phi_7323_;
                                                    let _e4142_ = bitcast<u32>(_e3283_[0].w);
                                                    let _e4143_ = (_e4142_ & 2139095040u);
                                                    if (_e4143_ == 2139095040u) {
                                                        phi_7339_ = true;
                                                    } else {
                                                        phi_7339_ = (_e4143_ == 0u);
                                                    }
                                                    let _e4147_ = phi_7339_;
                                                    let _e6983 = subgroupAdd(bitcast<f32>(select(_e4134_, 0u, _e4139_)));
                                                    let _e6987 = subgroupAdd(bitcast<f32>(select(_e4142_, 0u, _e4147_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e6983, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e6987, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7366_ = 128u;
                                                    loop {
                                                        let _e4155_ = phi_7366_;
                                                        let _e4156_ = (_e4155_ > 0u);
                                                        if _e4156_ {
                                                            if (_e3297_ < _e4155_) {
                                                                let _e4158_ = (_e3297_ + _e4155_);
                                                                let _e4159_ = (_e4158_ < 320u);
                                                                if _e4159_ {
                                                                } else {
                                                                    phi_11915_ = true;
                                                                    break;
                                                                }
                                                                let _e4161_ = buf_l[_e4158_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11915_ = true;
                                                                    break;
                                                                }
                                                                let _e4162_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4162_ + _e4161_);
                                                                if _e4159_ {
                                                                } else {
                                                                    phi_11915_ = true;
                                                                    break;
                                                                }
                                                                let _e4165_ = buf_r[_e4158_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11915_ = true;
                                                                    break;
                                                                }
                                                                let _e4166_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4166_ + _e4165_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7367_ = (_e4155_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7367_ = u32();
                                                        }
                                                        let _e4171_ = phi_7367_;
                                                        phi_7366_ = _e4171_;
                                                        phi_11915_ = _e4113_;
                                                        if !(_e4156_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4174_ = phi_11915_;
                                                    if _e4174_ {
                                                        break;
                                                    }
                                                    let _e4175_ = buf_l[0];
                                                    let _e4176_ = bitcast<u32>(_e4175_);
                                                    let _e4177_ = (_e4176_ & 2139095040u);
                                                    if (_e4177_ == 2139095040u) {
                                                        phi_7427_ = true;
                                                    } else {
                                                        phi_7427_ = (_e4177_ == 0u);
                                                    }
                                                    let _e4181_ = phi_7427_;
                                                    let _e4184_ = buf_r[0];
                                                    let _e4185_ = bitcast<u32>(_e4184_);
                                                    let _e4186_ = (_e4185_ & 2139095040u);
                                                    if (_e4186_ == 2139095040u) {
                                                        phi_7445_ = true;
                                                    } else {
                                                        phi_7445_ = (_e4186_ == 0u);
                                                    }
                                                    let _e4190_ = phi_7445_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4194_ = (_e4070_ < _e140_);
                                                        if _e4194_ {
                                                            if _e4194_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4070_] = vec4<f32>(bitcast<f32>(select(_e4115_, 0u, _e4120_)), bitcast<f32>(select(_e4124_, 0u, _e4129_)), bitcast<f32>(select(_e4176_, 0u, _e4181_)), bitcast<f32>(select(_e4185_, 0u, _e4190_)));
                                                        }
                                                    }
                                                    let _e4198_ = (_e3293_ + 7u);
                                                    let _e4201_ = bitcast<u32>(_e3283_[1].x);
                                                    let _e4202_ = (_e4201_ & 2139095040u);
                                                    if (_e4202_ == 2139095040u) {
                                                        phi_7481_ = true;
                                                    } else {
                                                        phi_7481_ = (_e4202_ == 0u);
                                                    }
                                                    let _e4206_ = phi_7481_;
                                                    let _e4209_ = bitcast<u32>(_e3283_[1].y);
                                                    let _e4210_ = (_e4209_ & 2139095040u);
                                                    if (_e4210_ == 2139095040u) {
                                                        phi_7497_ = true;
                                                    } else {
                                                        phi_7497_ = (_e4210_ == 0u);
                                                    }
                                                    let _e4214_ = phi_7497_;
                                                    let _e7101 = subgroupAdd(bitcast<f32>(select(_e4201_, 0u, _e4206_)));
                                                    let _e7105 = subgroupAdd(bitcast<f32>(select(_e4209_, 0u, _e4214_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7101, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7105, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7524_ = 128u;
                                                    loop {
                                                        let _e4222_ = phi_7524_;
                                                        let _e4223_ = (_e4222_ > 0u);
                                                        if _e4223_ {
                                                            if (_e3297_ < _e4222_) {
                                                                let _e4225_ = (_e3297_ + _e4222_);
                                                                let _e4226_ = (_e4225_ < 320u);
                                                                if _e4226_ {
                                                                } else {
                                                                    phi_11928_ = true;
                                                                    break;
                                                                }
                                                                let _e4228_ = buf_l[_e4225_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11928_ = true;
                                                                    break;
                                                                }
                                                                let _e4229_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4229_ + _e4228_);
                                                                if _e4226_ {
                                                                } else {
                                                                    phi_11928_ = true;
                                                                    break;
                                                                }
                                                                let _e4232_ = buf_r[_e4225_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11928_ = true;
                                                                    break;
                                                                }
                                                                let _e4233_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4233_ + _e4232_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7525_ = (_e4222_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7525_ = u32();
                                                        }
                                                        let _e4238_ = phi_7525_;
                                                        phi_7524_ = _e4238_;
                                                        phi_11928_ = _e4174_;
                                                        if !(_e4223_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4241_ = phi_11928_;
                                                    if _e4241_ {
                                                        break;
                                                    }
                                                    let _e4242_ = buf_l[0];
                                                    let _e4243_ = bitcast<u32>(_e4242_);
                                                    let _e4244_ = (_e4243_ & 2139095040u);
                                                    if (_e4244_ == 2139095040u) {
                                                        phi_7585_ = true;
                                                    } else {
                                                        phi_7585_ = (_e4244_ == 0u);
                                                    }
                                                    let _e4248_ = phi_7585_;
                                                    let _e4251_ = buf_r[0];
                                                    let _e4252_ = bitcast<u32>(_e4251_);
                                                    let _e4253_ = (_e4252_ & 2139095040u);
                                                    if (_e4253_ == 2139095040u) {
                                                        phi_7603_ = true;
                                                    } else {
                                                        phi_7603_ = (_e4253_ == 0u);
                                                    }
                                                    let _e4257_ = phi_7603_;
                                                    workgroupBarrier();
                                                    let _e4262_ = bitcast<u32>(_e3283_[1].z);
                                                    let _e4263_ = (_e4262_ & 2139095040u);
                                                    if (_e4263_ == 2139095040u) {
                                                        phi_7622_ = true;
                                                    } else {
                                                        phi_7622_ = (_e4263_ == 0u);
                                                    }
                                                    let _e4267_ = phi_7622_;
                                                    let _e4270_ = bitcast<u32>(_e3283_[1].w);
                                                    let _e4271_ = (_e4270_ & 2139095040u);
                                                    if (_e4271_ == 2139095040u) {
                                                        phi_7638_ = true;
                                                    } else {
                                                        phi_7638_ = (_e4271_ == 0u);
                                                    }
                                                    let _e4275_ = phi_7638_;
                                                    let _e7200 = subgroupAdd(bitcast<f32>(select(_e4262_, 0u, _e4267_)));
                                                    let _e7204 = subgroupAdd(bitcast<f32>(select(_e4270_, 0u, _e4275_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7200, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7204, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7665_ = 128u;
                                                    loop {
                                                        let _e4283_ = phi_7665_;
                                                        let _e4284_ = (_e4283_ > 0u);
                                                        if _e4284_ {
                                                            if (_e3297_ < _e4283_) {
                                                                let _e4286_ = (_e3297_ + _e4283_);
                                                                let _e4287_ = (_e4286_ < 320u);
                                                                if _e4287_ {
                                                                } else {
                                                                    phi_11943_ = true;
                                                                    break;
                                                                }
                                                                let _e4289_ = buf_l[_e4286_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11943_ = true;
                                                                    break;
                                                                }
                                                                let _e4290_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4290_ + _e4289_);
                                                                if _e4287_ {
                                                                } else {
                                                                    phi_11943_ = true;
                                                                    break;
                                                                }
                                                                let _e4293_ = buf_r[_e4286_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11943_ = true;
                                                                    break;
                                                                }
                                                                let _e4294_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4294_ + _e4293_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7666_ = (_e4283_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7666_ = u32();
                                                        }
                                                        let _e4299_ = phi_7666_;
                                                        phi_7665_ = _e4299_;
                                                        phi_11943_ = _e4241_;
                                                        if !(_e4284_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4302_ = phi_11943_;
                                                    if _e4302_ {
                                                        break;
                                                    }
                                                    let _e4303_ = buf_l[0];
                                                    let _e4304_ = bitcast<u32>(_e4303_);
                                                    let _e4305_ = (_e4304_ & 2139095040u);
                                                    if (_e4305_ == 2139095040u) {
                                                        phi_7726_ = true;
                                                    } else {
                                                        phi_7726_ = (_e4305_ == 0u);
                                                    }
                                                    let _e4309_ = phi_7726_;
                                                    let _e4312_ = buf_r[0];
                                                    let _e4313_ = bitcast<u32>(_e4312_);
                                                    let _e4314_ = (_e4313_ & 2139095040u);
                                                    if (_e4314_ == 2139095040u) {
                                                        phi_7744_ = true;
                                                    } else {
                                                        phi_7744_ = (_e4314_ == 0u);
                                                    }
                                                    let _e4318_ = phi_7744_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4322_ = (_e4198_ < _e140_);
                                                        if _e4322_ {
                                                            if _e4322_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4198_] = vec4<f32>(bitcast<f32>(select(_e4243_, 0u, _e4248_)), bitcast<f32>(select(_e4252_, 0u, _e4257_)), bitcast<f32>(select(_e4304_, 0u, _e4309_)), bitcast<f32>(select(_e4313_, 0u, _e4318_)));
                                                        }
                                                    }
                                                    let _e4326_ = (_e3293_ + 8u);
                                                    let _e4329_ = bitcast<u32>(_e3283_[2].x);
                                                    let _e4330_ = (_e4329_ & 2139095040u);
                                                    if (_e4330_ == 2139095040u) {
                                                        phi_7780_ = true;
                                                    } else {
                                                        phi_7780_ = (_e4330_ == 0u);
                                                    }
                                                    let _e4334_ = phi_7780_;
                                                    let _e4337_ = bitcast<u32>(_e3283_[2].y);
                                                    let _e4338_ = (_e4337_ & 2139095040u);
                                                    if (_e4338_ == 2139095040u) {
                                                        phi_7796_ = true;
                                                    } else {
                                                        phi_7796_ = (_e4338_ == 0u);
                                                    }
                                                    let _e4342_ = phi_7796_;
                                                    let _e7318 = subgroupAdd(bitcast<f32>(select(_e4329_, 0u, _e4334_)));
                                                    let _e7322 = subgroupAdd(bitcast<f32>(select(_e4337_, 0u, _e4342_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7318, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7322, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7823_ = 128u;
                                                    loop {
                                                        let _e4350_ = phi_7823_;
                                                        let _e4351_ = (_e4350_ > 0u);
                                                        if _e4351_ {
                                                            if (_e3297_ < _e4350_) {
                                                                let _e4353_ = (_e3297_ + _e4350_);
                                                                let _e4354_ = (_e4353_ < 320u);
                                                                if _e4354_ {
                                                                } else {
                                                                    phi_11956_ = true;
                                                                    break;
                                                                }
                                                                let _e4356_ = buf_l[_e4353_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11956_ = true;
                                                                    break;
                                                                }
                                                                let _e4357_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4357_ + _e4356_);
                                                                if _e4354_ {
                                                                } else {
                                                                    phi_11956_ = true;
                                                                    break;
                                                                }
                                                                let _e4360_ = buf_r[_e4353_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11956_ = true;
                                                                    break;
                                                                }
                                                                let _e4361_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4361_ + _e4360_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7824_ = (_e4350_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7824_ = u32();
                                                        }
                                                        let _e4366_ = phi_7824_;
                                                        phi_7823_ = _e4366_;
                                                        phi_11956_ = _e4302_;
                                                        if !(_e4351_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4369_ = phi_11956_;
                                                    if _e4369_ {
                                                        break;
                                                    }
                                                    let _e4370_ = buf_l[0];
                                                    let _e4371_ = bitcast<u32>(_e4370_);
                                                    let _e4372_ = (_e4371_ & 2139095040u);
                                                    if (_e4372_ == 2139095040u) {
                                                        phi_7884_ = true;
                                                    } else {
                                                        phi_7884_ = (_e4372_ == 0u);
                                                    }
                                                    let _e4376_ = phi_7884_;
                                                    let _e4379_ = buf_r[0];
                                                    let _e4380_ = bitcast<u32>(_e4379_);
                                                    let _e4381_ = (_e4380_ & 2139095040u);
                                                    if (_e4381_ == 2139095040u) {
                                                        phi_7902_ = true;
                                                    } else {
                                                        phi_7902_ = (_e4381_ == 0u);
                                                    }
                                                    let _e4385_ = phi_7902_;
                                                    workgroupBarrier();
                                                    let _e4390_ = bitcast<u32>(_e3283_[2].z);
                                                    let _e4391_ = (_e4390_ & 2139095040u);
                                                    if (_e4391_ == 2139095040u) {
                                                        phi_7921_ = true;
                                                    } else {
                                                        phi_7921_ = (_e4391_ == 0u);
                                                    }
                                                    let _e4395_ = phi_7921_;
                                                    let _e4398_ = bitcast<u32>(_e3283_[2].w);
                                                    let _e4399_ = (_e4398_ & 2139095040u);
                                                    if (_e4399_ == 2139095040u) {
                                                        phi_7937_ = true;
                                                    } else {
                                                        phi_7937_ = (_e4399_ == 0u);
                                                    }
                                                    let _e4403_ = phi_7937_;
                                                    let _e7417 = subgroupAdd(bitcast<f32>(select(_e4390_, 0u, _e4395_)));
                                                    let _e7421 = subgroupAdd(bitcast<f32>(select(_e4398_, 0u, _e4403_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7417, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7421, _e3316_);
                                                    workgroupBarrier();
                                                    phi_7964_ = 128u;
                                                    loop {
                                                        let _e4411_ = phi_7964_;
                                                        let _e4412_ = (_e4411_ > 0u);
                                                        if _e4412_ {
                                                            if (_e3297_ < _e4411_) {
                                                                let _e4414_ = (_e3297_ + _e4411_);
                                                                let _e4415_ = (_e4414_ < 320u);
                                                                if _e4415_ {
                                                                } else {
                                                                    phi_11971_ = true;
                                                                    break;
                                                                }
                                                                let _e4417_ = buf_l[_e4414_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11971_ = true;
                                                                    break;
                                                                }
                                                                let _e4418_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4418_ + _e4417_);
                                                                if _e4415_ {
                                                                } else {
                                                                    phi_11971_ = true;
                                                                    break;
                                                                }
                                                                let _e4421_ = buf_r[_e4414_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11971_ = true;
                                                                    break;
                                                                }
                                                                let _e4422_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4422_ + _e4421_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7965_ = (_e4411_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7965_ = u32();
                                                        }
                                                        let _e4427_ = phi_7965_;
                                                        phi_7964_ = _e4427_;
                                                        phi_11971_ = _e4369_;
                                                        if !(_e4412_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4430_ = phi_11971_;
                                                    if _e4430_ {
                                                        break;
                                                    }
                                                    let _e4431_ = buf_l[0];
                                                    let _e4432_ = bitcast<u32>(_e4431_);
                                                    let _e4433_ = (_e4432_ & 2139095040u);
                                                    if (_e4433_ == 2139095040u) {
                                                        phi_8025_ = true;
                                                    } else {
                                                        phi_8025_ = (_e4433_ == 0u);
                                                    }
                                                    let _e4437_ = phi_8025_;
                                                    let _e4440_ = buf_r[0];
                                                    let _e4441_ = bitcast<u32>(_e4440_);
                                                    let _e4442_ = (_e4441_ & 2139095040u);
                                                    if (_e4442_ == 2139095040u) {
                                                        phi_8043_ = true;
                                                    } else {
                                                        phi_8043_ = (_e4442_ == 0u);
                                                    }
                                                    let _e4446_ = phi_8043_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4450_ = (_e4326_ < _e140_);
                                                        if _e4450_ {
                                                            if _e4450_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4326_] = vec4<f32>(bitcast<f32>(select(_e4371_, 0u, _e4376_)), bitcast<f32>(select(_e4380_, 0u, _e4385_)), bitcast<f32>(select(_e4432_, 0u, _e4437_)), bitcast<f32>(select(_e4441_, 0u, _e4446_)));
                                                        }
                                                    }
                                                    let _e4454_ = (_e3293_ + 9u);
                                                    let _e4457_ = bitcast<u32>(_e3281_[0].x);
                                                    let _e4458_ = (_e4457_ & 2139095040u);
                                                    if (_e4458_ == 2139095040u) {
                                                        phi_8079_ = true;
                                                    } else {
                                                        phi_8079_ = (_e4458_ == 0u);
                                                    }
                                                    let _e4462_ = phi_8079_;
                                                    let _e4465_ = bitcast<u32>(_e3281_[0].y);
                                                    let _e4466_ = (_e4465_ & 2139095040u);
                                                    if (_e4466_ == 2139095040u) {
                                                        phi_8095_ = true;
                                                    } else {
                                                        phi_8095_ = (_e4466_ == 0u);
                                                    }
                                                    let _e4470_ = phi_8095_;
                                                    let _e7535 = subgroupAdd(bitcast<f32>(select(_e4457_, 0u, _e4462_)));
                                                    let _e7539 = subgroupAdd(bitcast<f32>(select(_e4465_, 0u, _e4470_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7535, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7539, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8122_ = 128u;
                                                    loop {
                                                        let _e4478_ = phi_8122_;
                                                        let _e4479_ = (_e4478_ > 0u);
                                                        if _e4479_ {
                                                            if (_e3297_ < _e4478_) {
                                                                let _e4481_ = (_e3297_ + _e4478_);
                                                                let _e4482_ = (_e4481_ < 320u);
                                                                if _e4482_ {
                                                                } else {
                                                                    phi_11984_ = true;
                                                                    break;
                                                                }
                                                                let _e4484_ = buf_l[_e4481_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11984_ = true;
                                                                    break;
                                                                }
                                                                let _e4485_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4485_ + _e4484_);
                                                                if _e4482_ {
                                                                } else {
                                                                    phi_11984_ = true;
                                                                    break;
                                                                }
                                                                let _e4488_ = buf_r[_e4481_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11984_ = true;
                                                                    break;
                                                                }
                                                                let _e4489_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4489_ + _e4488_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8123_ = (_e4478_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8123_ = u32();
                                                        }
                                                        let _e4494_ = phi_8123_;
                                                        phi_8122_ = _e4494_;
                                                        phi_11984_ = _e4430_;
                                                        if !(_e4479_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4497_ = phi_11984_;
                                                    if _e4497_ {
                                                        break;
                                                    }
                                                    let _e4498_ = buf_l[0];
                                                    let _e4499_ = bitcast<u32>(_e4498_);
                                                    let _e4500_ = (_e4499_ & 2139095040u);
                                                    if (_e4500_ == 2139095040u) {
                                                        phi_8183_ = true;
                                                    } else {
                                                        phi_8183_ = (_e4500_ == 0u);
                                                    }
                                                    let _e4504_ = phi_8183_;
                                                    let _e4507_ = buf_r[0];
                                                    let _e4508_ = bitcast<u32>(_e4507_);
                                                    let _e4509_ = (_e4508_ & 2139095040u);
                                                    if (_e4509_ == 2139095040u) {
                                                        phi_8201_ = true;
                                                    } else {
                                                        phi_8201_ = (_e4509_ == 0u);
                                                    }
                                                    let _e4513_ = phi_8201_;
                                                    workgroupBarrier();
                                                    let _e4518_ = bitcast<u32>(_e3281_[0].z);
                                                    let _e4519_ = (_e4518_ & 2139095040u);
                                                    if (_e4519_ == 2139095040u) {
                                                        phi_8220_ = true;
                                                    } else {
                                                        phi_8220_ = (_e4519_ == 0u);
                                                    }
                                                    let _e4523_ = phi_8220_;
                                                    let _e4526_ = bitcast<u32>(_e3281_[0].w);
                                                    let _e4527_ = (_e4526_ & 2139095040u);
                                                    if (_e4527_ == 2139095040u) {
                                                        phi_8236_ = true;
                                                    } else {
                                                        phi_8236_ = (_e4527_ == 0u);
                                                    }
                                                    let _e4531_ = phi_8236_;
                                                    let _e7634 = subgroupAdd(bitcast<f32>(select(_e4518_, 0u, _e4523_)));
                                                    let _e7638 = subgroupAdd(bitcast<f32>(select(_e4526_, 0u, _e4531_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7634, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7638, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8263_ = 128u;
                                                    loop {
                                                        let _e4539_ = phi_8263_;
                                                        let _e4540_ = (_e4539_ > 0u);
                                                        if _e4540_ {
                                                            if (_e3297_ < _e4539_) {
                                                                let _e4542_ = (_e3297_ + _e4539_);
                                                                let _e4543_ = (_e4542_ < 320u);
                                                                if _e4543_ {
                                                                } else {
                                                                    phi_11999_ = true;
                                                                    break;
                                                                }
                                                                let _e4545_ = buf_l[_e4542_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11999_ = true;
                                                                    break;
                                                                }
                                                                let _e4546_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4546_ + _e4545_);
                                                                if _e4543_ {
                                                                } else {
                                                                    phi_11999_ = true;
                                                                    break;
                                                                }
                                                                let _e4549_ = buf_r[_e4542_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_11999_ = true;
                                                                    break;
                                                                }
                                                                let _e4550_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4550_ + _e4549_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8264_ = (_e4539_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8264_ = u32();
                                                        }
                                                        let _e4555_ = phi_8264_;
                                                        phi_8263_ = _e4555_;
                                                        phi_11999_ = _e4497_;
                                                        if !(_e4540_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4558_ = phi_11999_;
                                                    if _e4558_ {
                                                        break;
                                                    }
                                                    let _e4559_ = buf_l[0];
                                                    let _e4560_ = bitcast<u32>(_e4559_);
                                                    let _e4561_ = (_e4560_ & 2139095040u);
                                                    if (_e4561_ == 2139095040u) {
                                                        phi_8324_ = true;
                                                    } else {
                                                        phi_8324_ = (_e4561_ == 0u);
                                                    }
                                                    let _e4565_ = phi_8324_;
                                                    let _e4568_ = buf_r[0];
                                                    let _e4569_ = bitcast<u32>(_e4568_);
                                                    let _e4570_ = (_e4569_ & 2139095040u);
                                                    if (_e4570_ == 2139095040u) {
                                                        phi_8342_ = true;
                                                    } else {
                                                        phi_8342_ = (_e4570_ == 0u);
                                                    }
                                                    let _e4574_ = phi_8342_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4578_ = (_e4454_ < _e140_);
                                                        if _e4578_ {
                                                            if _e4578_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4454_] = vec4<f32>(bitcast<f32>(select(_e4499_, 0u, _e4504_)), bitcast<f32>(select(_e4508_, 0u, _e4513_)), bitcast<f32>(select(_e4560_, 0u, _e4565_)), bitcast<f32>(select(_e4569_, 0u, _e4574_)));
                                                        }
                                                    }
                                                    let _e4582_ = (_e3293_ + 10u);
                                                    let _e4585_ = bitcast<u32>(_e3281_[1].x);
                                                    let _e4586_ = (_e4585_ & 2139095040u);
                                                    if (_e4586_ == 2139095040u) {
                                                        phi_8378_ = true;
                                                    } else {
                                                        phi_8378_ = (_e4586_ == 0u);
                                                    }
                                                    let _e4590_ = phi_8378_;
                                                    let _e4593_ = bitcast<u32>(_e3281_[1].y);
                                                    let _e4594_ = (_e4593_ & 2139095040u);
                                                    if (_e4594_ == 2139095040u) {
                                                        phi_8394_ = true;
                                                    } else {
                                                        phi_8394_ = (_e4594_ == 0u);
                                                    }
                                                    let _e4598_ = phi_8394_;
                                                    let _e7752 = subgroupAdd(bitcast<f32>(select(_e4585_, 0u, _e4590_)));
                                                    let _e7756 = subgroupAdd(bitcast<f32>(select(_e4593_, 0u, _e4598_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7752, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7756, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8421_ = 128u;
                                                    loop {
                                                        let _e4606_ = phi_8421_;
                                                        let _e4607_ = (_e4606_ > 0u);
                                                        if _e4607_ {
                                                            if (_e3297_ < _e4606_) {
                                                                let _e4609_ = (_e3297_ + _e4606_);
                                                                let _e4610_ = (_e4609_ < 320u);
                                                                if _e4610_ {
                                                                } else {
                                                                    phi_12012_ = true;
                                                                    break;
                                                                }
                                                                let _e4612_ = buf_l[_e4609_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12012_ = true;
                                                                    break;
                                                                }
                                                                let _e4613_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4613_ + _e4612_);
                                                                if _e4610_ {
                                                                } else {
                                                                    phi_12012_ = true;
                                                                    break;
                                                                }
                                                                let _e4616_ = buf_r[_e4609_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12012_ = true;
                                                                    break;
                                                                }
                                                                let _e4617_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4617_ + _e4616_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8422_ = (_e4606_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8422_ = u32();
                                                        }
                                                        let _e4622_ = phi_8422_;
                                                        phi_8421_ = _e4622_;
                                                        phi_12012_ = _e4558_;
                                                        if !(_e4607_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4625_ = phi_12012_;
                                                    if _e4625_ {
                                                        break;
                                                    }
                                                    let _e4626_ = buf_l[0];
                                                    let _e4627_ = bitcast<u32>(_e4626_);
                                                    let _e4628_ = (_e4627_ & 2139095040u);
                                                    if (_e4628_ == 2139095040u) {
                                                        phi_8482_ = true;
                                                    } else {
                                                        phi_8482_ = (_e4628_ == 0u);
                                                    }
                                                    let _e4632_ = phi_8482_;
                                                    let _e4635_ = buf_r[0];
                                                    let _e4636_ = bitcast<u32>(_e4635_);
                                                    let _e4637_ = (_e4636_ & 2139095040u);
                                                    if (_e4637_ == 2139095040u) {
                                                        phi_8500_ = true;
                                                    } else {
                                                        phi_8500_ = (_e4637_ == 0u);
                                                    }
                                                    let _e4641_ = phi_8500_;
                                                    workgroupBarrier();
                                                    let _e4646_ = bitcast<u32>(_e3281_[1].z);
                                                    let _e4647_ = (_e4646_ & 2139095040u);
                                                    if (_e4647_ == 2139095040u) {
                                                        phi_8519_ = true;
                                                    } else {
                                                        phi_8519_ = (_e4647_ == 0u);
                                                    }
                                                    let _e4651_ = phi_8519_;
                                                    let _e4654_ = bitcast<u32>(_e3281_[1].w);
                                                    let _e4655_ = (_e4654_ & 2139095040u);
                                                    if (_e4655_ == 2139095040u) {
                                                        phi_8535_ = true;
                                                    } else {
                                                        phi_8535_ = (_e4655_ == 0u);
                                                    }
                                                    let _e4659_ = phi_8535_;
                                                    let _e7851 = subgroupAdd(bitcast<f32>(select(_e4646_, 0u, _e4651_)));
                                                    let _e7855 = subgroupAdd(bitcast<f32>(select(_e4654_, 0u, _e4659_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7851, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7855, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8562_ = 128u;
                                                    loop {
                                                        let _e4667_ = phi_8562_;
                                                        let _e4668_ = (_e4667_ > 0u);
                                                        if _e4668_ {
                                                            if (_e3297_ < _e4667_) {
                                                                let _e4670_ = (_e3297_ + _e4667_);
                                                                let _e4671_ = (_e4670_ < 320u);
                                                                if _e4671_ {
                                                                } else {
                                                                    phi_12027_ = true;
                                                                    break;
                                                                }
                                                                let _e4673_ = buf_l[_e4670_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12027_ = true;
                                                                    break;
                                                                }
                                                                let _e4674_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4674_ + _e4673_);
                                                                if _e4671_ {
                                                                } else {
                                                                    phi_12027_ = true;
                                                                    break;
                                                                }
                                                                let _e4677_ = buf_r[_e4670_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12027_ = true;
                                                                    break;
                                                                }
                                                                let _e4678_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4678_ + _e4677_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8563_ = (_e4667_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8563_ = u32();
                                                        }
                                                        let _e4683_ = phi_8563_;
                                                        phi_8562_ = _e4683_;
                                                        phi_12027_ = _e4625_;
                                                        if !(_e4668_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4686_ = phi_12027_;
                                                    if _e4686_ {
                                                        break;
                                                    }
                                                    let _e4687_ = buf_l[0];
                                                    let _e4688_ = bitcast<u32>(_e4687_);
                                                    let _e4689_ = (_e4688_ & 2139095040u);
                                                    if (_e4689_ == 2139095040u) {
                                                        phi_8623_ = true;
                                                    } else {
                                                        phi_8623_ = (_e4689_ == 0u);
                                                    }
                                                    let _e4693_ = phi_8623_;
                                                    let _e4696_ = buf_r[0];
                                                    let _e4697_ = bitcast<u32>(_e4696_);
                                                    let _e4698_ = (_e4697_ & 2139095040u);
                                                    if (_e4698_ == 2139095040u) {
                                                        phi_8641_ = true;
                                                    } else {
                                                        phi_8641_ = (_e4698_ == 0u);
                                                    }
                                                    let _e4702_ = phi_8641_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4706_ = (_e4582_ < _e140_);
                                                        if _e4706_ {
                                                            if _e4706_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4582_] = vec4<f32>(bitcast<f32>(select(_e4627_, 0u, _e4632_)), bitcast<f32>(select(_e4636_, 0u, _e4641_)), bitcast<f32>(select(_e4688_, 0u, _e4693_)), bitcast<f32>(select(_e4697_, 0u, _e4702_)));
                                                        }
                                                    }
                                                    let _e4710_ = (_e3293_ + 11u);
                                                    let _e4713_ = bitcast<u32>(_e3281_[2].x);
                                                    let _e4714_ = (_e4713_ & 2139095040u);
                                                    if (_e4714_ == 2139095040u) {
                                                        phi_8677_ = true;
                                                    } else {
                                                        phi_8677_ = (_e4714_ == 0u);
                                                    }
                                                    let _e4718_ = phi_8677_;
                                                    let _e4721_ = bitcast<u32>(_e3281_[2].y);
                                                    let _e4722_ = (_e4721_ & 2139095040u);
                                                    if (_e4722_ == 2139095040u) {
                                                        phi_8693_ = true;
                                                    } else {
                                                        phi_8693_ = (_e4722_ == 0u);
                                                    }
                                                    let _e4726_ = phi_8693_;
                                                    let _e7969 = subgroupAdd(bitcast<f32>(select(_e4713_, 0u, _e4718_)));
                                                    let _e7973 = subgroupAdd(bitcast<f32>(select(_e4721_, 0u, _e4726_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e7969, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e7973, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8720_ = 128u;
                                                    loop {
                                                        let _e4734_ = phi_8720_;
                                                        let _e4735_ = (_e4734_ > 0u);
                                                        if _e4735_ {
                                                            if (_e3297_ < _e4734_) {
                                                                let _e4737_ = (_e3297_ + _e4734_);
                                                                let _e4738_ = (_e4737_ < 320u);
                                                                if _e4738_ {
                                                                } else {
                                                                    phi_12040_ = true;
                                                                    break;
                                                                }
                                                                let _e4740_ = buf_l[_e4737_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12040_ = true;
                                                                    break;
                                                                }
                                                                let _e4741_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4741_ + _e4740_);
                                                                if _e4738_ {
                                                                } else {
                                                                    phi_12040_ = true;
                                                                    break;
                                                                }
                                                                let _e4744_ = buf_r[_e4737_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12040_ = true;
                                                                    break;
                                                                }
                                                                let _e4745_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4745_ + _e4744_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8721_ = (_e4734_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8721_ = u32();
                                                        }
                                                        let _e4750_ = phi_8721_;
                                                        phi_8720_ = _e4750_;
                                                        phi_12040_ = _e4686_;
                                                        if !(_e4735_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4753_ = phi_12040_;
                                                    if _e4753_ {
                                                        break;
                                                    }
                                                    let _e4754_ = buf_l[0];
                                                    let _e4755_ = bitcast<u32>(_e4754_);
                                                    let _e4756_ = (_e4755_ & 2139095040u);
                                                    if (_e4756_ == 2139095040u) {
                                                        phi_8781_ = true;
                                                    } else {
                                                        phi_8781_ = (_e4756_ == 0u);
                                                    }
                                                    let _e4760_ = phi_8781_;
                                                    let _e4763_ = buf_r[0];
                                                    let _e4764_ = bitcast<u32>(_e4763_);
                                                    let _e4765_ = (_e4764_ & 2139095040u);
                                                    if (_e4765_ == 2139095040u) {
                                                        phi_8799_ = true;
                                                    } else {
                                                        phi_8799_ = (_e4765_ == 0u);
                                                    }
                                                    let _e4769_ = phi_8799_;
                                                    workgroupBarrier();
                                                    let _e4774_ = bitcast<u32>(_e3281_[2].z);
                                                    let _e4775_ = (_e4774_ & 2139095040u);
                                                    if (_e4775_ == 2139095040u) {
                                                        phi_8818_ = true;
                                                    } else {
                                                        phi_8818_ = (_e4775_ == 0u);
                                                    }
                                                    let _e4779_ = phi_8818_;
                                                    let _e4782_ = bitcast<u32>(_e3281_[2].w);
                                                    let _e4783_ = (_e4782_ & 2139095040u);
                                                    if (_e4783_ == 2139095040u) {
                                                        phi_8834_ = true;
                                                    } else {
                                                        phi_8834_ = (_e4783_ == 0u);
                                                    }
                                                    let _e4787_ = phi_8834_;
                                                    let _e8068 = subgroupAdd(bitcast<f32>(select(_e4774_, 0u, _e4779_)));
                                                    let _e8072 = subgroupAdd(bitcast<f32>(select(_e4782_, 0u, _e4787_)));
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3297_] = select(0f, _e8068, _e3316_);
                                                    if _e3319_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3297_] = select(0f, _e8072, _e3316_);
                                                    workgroupBarrier();
                                                    phi_8861_ = 128u;
                                                    loop {
                                                        let _e4795_ = phi_8861_;
                                                        let _e4796_ = (_e4795_ > 0u);
                                                        if _e4796_ {
                                                            if (_e3297_ < _e4795_) {
                                                                let _e4798_ = (_e3297_ + _e4795_);
                                                                let _e4799_ = (_e4798_ < 320u);
                                                                if _e4799_ {
                                                                } else {
                                                                    phi_12055_ = true;
                                                                    break;
                                                                }
                                                                let _e4801_ = buf_l[_e4798_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12055_ = true;
                                                                    break;
                                                                }
                                                                let _e4802_ = buf_l[_e3297_];
                                                                buf_l[_e3297_] = (_e4802_ + _e4801_);
                                                                if _e4799_ {
                                                                } else {
                                                                    phi_12055_ = true;
                                                                    break;
                                                                }
                                                                let _e4805_ = buf_r[_e4798_];
                                                                if _e3319_ {
                                                                } else {
                                                                    phi_12055_ = true;
                                                                    break;
                                                                }
                                                                let _e4806_ = buf_r[_e3297_];
                                                                buf_r[_e3297_] = (_e4806_ + _e4805_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8862_ = (_e4795_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8862_ = u32();
                                                        }
                                                        let _e4811_ = phi_8862_;
                                                        phi_8861_ = _e4811_;
                                                        phi_12055_ = _e4753_;
                                                        if !(_e4796_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4814_ = phi_12055_;
                                                    if _e4814_ {
                                                        break;
                                                    }
                                                    let _e4815_ = buf_l[0];
                                                    let _e4816_ = bitcast<u32>(_e4815_);
                                                    let _e4817_ = (_e4816_ & 2139095040u);
                                                    if (_e4817_ == 2139095040u) {
                                                        phi_8922_ = true;
                                                    } else {
                                                        phi_8922_ = (_e4817_ == 0u);
                                                    }
                                                    let _e4821_ = phi_8922_;
                                                    let _e4824_ = buf_r[0];
                                                    let _e4825_ = bitcast<u32>(_e4824_);
                                                    let _e4826_ = (_e4825_ & 2139095040u);
                                                    if (_e4826_ == 2139095040u) {
                                                        phi_8940_ = true;
                                                    } else {
                                                        phi_8940_ = (_e4826_ == 0u);
                                                    }
                                                    let _e4830_ = phi_8940_;
                                                    workgroupBarrier();
                                                    if _e3424_ {
                                                        let _e4834_ = (_e4710_ < _e140_);
                                                        if _e4834_ {
                                                            if _e4834_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4710_] = vec4<f32>(bitcast<f32>(select(_e4755_, 0u, _e4760_)), bitcast<f32>(select(_e4764_, 0u, _e4769_)), bitcast<f32>(select(_e4816_, 0u, _e4821_)), bitcast<f32>(select(_e4825_, 0u, _e4830_)));
                                                        }
                                                    }
                                                    phi_12077_ = _e4814_;
                                                }
                                                let _e4838_ = phi_12077_;
                                                let _e4839_ = bitcast<u32>(_e3279_);
                                                let _e4840_ = (_e4839_ & 2139095040u);
                                                if (_e4840_ == 2139095040u) {
                                                    phi_8972_ = true;
                                                } else {
                                                    phi_8972_ = (_e4840_ == 0u);
                                                }
                                                let _e4844_ = phi_8972_;
                                                let _e8172 = subgroupAdd(bitcast<f32>(select(_e4839_, 0u, _e4844_)));
                                                let _e8174 = subgroupAdd(0f);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3297_] = select(0f, _e8172, _e3316_);
                                                if _e3319_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3297_] = select(0f, _e8174, _e3316_);
                                                workgroupBarrier();
                                                phi_9015_ = 128u;
                                                loop {
                                                    let _e4852_ = phi_9015_;
                                                    let _e4853_ = (_e4852_ > 0u);
                                                    if _e4853_ {
                                                        if (_e3297_ < _e4852_) {
                                                            let _e4855_ = (_e3297_ + _e4852_);
                                                            let _e4856_ = (_e4855_ < 320u);
                                                            if _e4856_ {
                                                            } else {
                                                                phi_12068_ = true;
                                                                break;
                                                            }
                                                            let _e4858_ = buf_l[_e4855_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_12068_ = true;
                                                                break;
                                                            }
                                                            let _e4859_ = buf_l[_e3297_];
                                                            buf_l[_e3297_] = (_e4859_ + _e4858_);
                                                            if _e4856_ {
                                                            } else {
                                                                phi_12068_ = true;
                                                                break;
                                                            }
                                                            let _e4862_ = buf_r[_e4855_];
                                                            if _e3319_ {
                                                            } else {
                                                                phi_12068_ = true;
                                                                break;
                                                            }
                                                            let _e4863_ = buf_r[_e3297_];
                                                            buf_r[_e3297_] = (_e4863_ + _e4862_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_9016_ = (_e4852_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_9016_ = u32();
                                                    }
                                                    let _e4868_ = phi_9016_;
                                                    phi_9015_ = _e4868_;
                                                    phi_12068_ = _e4838_;
                                                    if !(_e4853_) {
                                                        break;
                                                    }
                                                }
                                                let _e4871_ = phi_12068_;
                                                if _e4871_ {
                                                    break;
                                                }
                                                let _e4872_ = buf_l[0];
                                                let _e4873_ = bitcast<u32>(_e4872_);
                                                let _e4874_ = (_e4873_ & 2139095040u);
                                                if (_e4874_ == 2139095040u) {
                                                    phi_9076_ = true;
                                                } else {
                                                    phi_9076_ = (_e4874_ == 0u);
                                                }
                                                let _e4878_ = phi_9076_;
                                                workgroupBarrier();
                                                if _e3424_ {
                                                    let _e4881_ = (_e3293_ + 12u);
                                                    let _e4883_ = (_e4881_ < _e140_);
                                                    if _e4883_ {
                                                        if _e4883_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e4881_] = vec4<f32>(bitcast<f32>(select(_e4873_, 0u, _e4878_)), 0f, 0f, 0f);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    if (_e161_ != 1u) {
                                    } else {
                                        let _e4889_ = uniforms.member.member_6_;
                                        let _e4891_ = ((_e4889_ & 1u) != 0u);
                                        let _e4894_ = uniforms.member.member_5_;
                                        let _e4895_ = (_e4894_ == 3u);
                                        let _e4896_ = select(1u, 2u, _e4895_);
                                        let _e4897_ = (_e4894_ != 0u);
                                        let _e4900_ = (_e124_.x * 256u);
                                        if (_e124_.z >= _e154_) {
                                        } else {
                                            if (_e4900_ >= _e145_) {
                                            } else {
                                                let _e4903_ = (_e4900_ + _e142_);
                                                if (_e4903_ >= _e145_) {
                                                    phi_11406_ = false;
                                                    phi_9790_ = type_21_(0f, 0f);
                                                } else {
                                                    let _e4905_ = select(6u, 3u, _e4891_);
                                                    phi_9150_ = 0u;
                                                    phi_9153_ = 0f;
                                                    phi_9155_ = 0f;
                                                    loop {
                                                        let _e4907_ = phi_9150_;
                                                        let _e4909_ = phi_9153_;
                                                        let _e4911_ = phi_9155_;
                                                        local_56_ = _e4911_;
                                                        local_57_ = _e4909_;
                                                        let _e4912_ = (_e4907_ < _e151_);
                                                        if _e4912_ {
                                                            let _e4914_ = ((_e124_.z * _e151_) + _e4907_);
                                                            let _e4915_ = (_e4914_ * 16u);
                                                            let _e4916_ = (_e4915_ + 12u);
                                                            let _e4917_ = (_e4916_ < _e132_);
                                                            if _e4917_ {
                                                                if _e4917_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4920_ = readout_params.member[_e4916_];
                                                                phi_9178_ = _e4920_;
                                                            } else {
                                                                phi_9178_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4922_ = phi_9178_;
                                                            let _e4924_ = bitcast<u32>(_e4922_.x);
                                                            let _e4925_ = (_e4924_ & 2139095040u);
                                                            if (_e4925_ == 2139095040u) {
                                                                phi_9190_ = true;
                                                            } else {
                                                                phi_9190_ = (_e4925_ == 0u);
                                                            }
                                                            let _e4929_ = phi_9190_;
                                                            let _e4931_ = bitcast<f32>(select(_e4924_, 0u, _e4929_));
                                                            let _e4932_ = (_e4914_ * _e145_);
                                                            let _e4934_ = ((_e4932_ + _e4903_) * _e4905_);
                                                            let _e4935_ = (_e4934_ < _e130_);
                                                            if _e4935_ {
                                                                if _e4935_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4938_ = l4_taps.member[_e4934_];
                                                                phi_9210_ = _e4938_;
                                                            } else {
                                                                phi_9210_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4940_ = phi_9210_;
                                                            let _e4941_ = (_e4934_ + 1u);
                                                            let _e4942_ = (_e4941_ < _e130_);
                                                            if _e4942_ {
                                                                if _e4942_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4945_ = l4_taps.member[_e4941_];
                                                                phi_9223_ = _e4945_;
                                                            } else {
                                                                phi_9223_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4947_ = phi_9223_;
                                                            let _e4948_ = (_e4934_ + 2u);
                                                            let _e4949_ = (_e4948_ < _e130_);
                                                            if _e4949_ {
                                                                if _e4949_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4952_ = l4_taps.member[_e4948_];
                                                                phi_9236_ = _e4952_;
                                                            } else {
                                                                phi_9236_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4954_ = phi_9236_;
                                                            let _e4955_ = (_e4915_ + 3u);
                                                            let _e4956_ = (_e4955_ < _e132_);
                                                            if _e4956_ {
                                                                if _e4956_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4959_ = readout_params.member[_e4955_];
                                                                phi_9249_ = _e4959_;
                                                            } else {
                                                                phi_9249_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4961_ = phi_9249_;
                                                            let _e4962_ = (_e4915_ + 4u);
                                                            let _e4963_ = (_e4962_ < _e132_);
                                                            if _e4963_ {
                                                                if _e4963_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4966_ = readout_params.member[_e4962_];
                                                                phi_9262_ = _e4966_;
                                                            } else {
                                                                phi_9262_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4968_ = phi_9262_;
                                                            let _e4969_ = (_e4915_ + 5u);
                                                            let _e4970_ = (_e4969_ < _e132_);
                                                            if _e4970_ {
                                                                if _e4970_ {
                                                                } else {
                                                                    phi_11343_ = true;
                                                                    break;
                                                                }
                                                                let _e4973_ = readout_params.member[_e4969_];
                                                                phi_9275_ = _e4973_;
                                                            } else {
                                                                phi_9275_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4975_ = phi_9275_;
                                                            let _e5023_ = (_e4903_ >= _e4896_);
                                                            if _e5023_ {
                                                                let _e5026_ = ((_e4932_ + (_e4903_ - _e4896_)) * _e4905_);
                                                                let _e5027_ = (_e5026_ < _e128_);
                                                                if _e5027_ {
                                                                    if _e5027_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5030_ = l2_taps.member[_e5026_];
                                                                    phi_9342_ = _e5030_;
                                                                } else {
                                                                    phi_9342_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5032_ = phi_9342_;
                                                                let _e5033_ = (_e5026_ + 1u);
                                                                let _e5034_ = (_e5033_ < _e128_);
                                                                if _e5034_ {
                                                                    if _e5034_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5037_ = l2_taps.member[_e5033_];
                                                                    phi_9355_ = _e5037_;
                                                                } else {
                                                                    phi_9355_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5039_ = phi_9355_;
                                                                let _e5040_ = (_e5026_ + 2u);
                                                                let _e5041_ = (_e5040_ < _e128_);
                                                                if _e5041_ {
                                                                    if _e5041_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5044_ = l2_taps.member[_e5040_];
                                                                    phi_9368_ = _e5044_;
                                                                } else {
                                                                    phi_9368_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5046_ = phi_9368_;
                                                                let _e5047_ = (_e4915_ < _e132_);
                                                                if _e5047_ {
                                                                    if _e5047_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5050_ = readout_params.member[_e4915_];
                                                                    phi_9380_ = _e5050_;
                                                                } else {
                                                                    phi_9380_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5052_ = phi_9380_;
                                                                let _e5053_ = (_e4915_ + 1u);
                                                                let _e5054_ = (_e5053_ < _e132_);
                                                                if _e5054_ {
                                                                    if _e5054_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5057_ = readout_params.member[_e5053_];
                                                                    phi_9393_ = _e5057_;
                                                                } else {
                                                                    phi_9393_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5059_ = phi_9393_;
                                                                let _e5060_ = (_e4915_ + 2u);
                                                                let _e5061_ = (_e5060_ < _e132_);
                                                                if _e5061_ {
                                                                    if _e5061_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5064_ = readout_params.member[_e5060_];
                                                                    phi_9406_ = _e5064_;
                                                                } else {
                                                                    phi_9406_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5066_ = phi_9406_;
                                                                phi_9454_ = (((((_e5032_.x * _e5052_.x) + (_e5039_.x * _e5059_.x)) + (_e5046_.x * _e5066_.x)) + (((_e5032_.y * _e5052_.y) + (_e5039_.y * _e5059_.y)) + (_e5046_.y * _e5066_.y))) + ((((_e5032_.z * _e5052_.z) + (_e5039_.z * _e5059_.z)) + (_e5046_.z * _e5066_.z)) + (((_e5032_.w * _e5052_.w) + (_e5039_.w * _e5059_.w)) + (_e5046_.w * _e5066_.w))));
                                                            } else {
                                                                phi_9454_ = 0f;
                                                            }
                                                            let _e5115_ = phi_9454_;
                                                            let _e5118_ = bitcast<u32>((_e4931_ * (_e5115_ + (((((_e4940_.x * _e4961_.x) + (_e4947_.x * _e4968_.x)) + (_e4954_.x * _e4975_.x)) + (((_e4940_.y * _e4961_.y) + (_e4947_.y * _e4968_.y)) + (_e4954_.y * _e4975_.y))) + ((((_e4940_.z * _e4961_.z) + (_e4947_.z * _e4968_.z)) + (_e4954_.z * _e4975_.z)) + (((_e4940_.w * _e4961_.w) + (_e4947_.w * _e4968_.w)) + (_e4954_.w * _e4975_.w)))))));
                                                            let _e5119_ = (_e5118_ & 2139095040u);
                                                            if (_e5119_ == 2139095040u) {
                                                                phi_9467_ = true;
                                                            } else {
                                                                phi_9467_ = (_e5119_ == 0u);
                                                            }
                                                            let _e5123_ = phi_9467_;
                                                            if _e4891_ {
                                                                phi_9755_ = _e4909_;
                                                            } else {
                                                                let _e5127_ = (_e4934_ + 3u);
                                                                let _e5128_ = (_e5127_ < _e130_);
                                                                if _e5128_ {
                                                                    if _e5128_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5131_ = l4_taps.member[_e5127_];
                                                                    phi_9489_ = _e5131_;
                                                                } else {
                                                                    phi_9489_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5133_ = phi_9489_;
                                                                let _e5134_ = (_e4934_ + 4u);
                                                                let _e5135_ = (_e5134_ < _e130_);
                                                                if _e5135_ {
                                                                    if _e5135_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5138_ = l4_taps.member[_e5134_];
                                                                    phi_9502_ = _e5138_;
                                                                } else {
                                                                    phi_9502_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5140_ = phi_9502_;
                                                                let _e5141_ = (_e4934_ + 5u);
                                                                let _e5142_ = (_e5141_ < _e130_);
                                                                if _e5142_ {
                                                                    if _e5142_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5145_ = l4_taps.member[_e5141_];
                                                                    phi_9515_ = _e5145_;
                                                                } else {
                                                                    phi_9515_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5147_ = phi_9515_;
                                                                let _e5148_ = (_e4915_ + 9u);
                                                                let _e5149_ = (_e5148_ < _e132_);
                                                                if _e5149_ {
                                                                    if _e5149_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5152_ = readout_params.member[_e5148_];
                                                                    phi_9528_ = _e5152_;
                                                                } else {
                                                                    phi_9528_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5154_ = phi_9528_;
                                                                let _e5155_ = (_e4915_ + 10u);
                                                                let _e5156_ = (_e5155_ < _e132_);
                                                                if _e5156_ {
                                                                    if _e5156_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5159_ = readout_params.member[_e5155_];
                                                                    phi_9541_ = _e5159_;
                                                                } else {
                                                                    phi_9541_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5161_ = phi_9541_;
                                                                let _e5162_ = (_e4915_ + 11u);
                                                                let _e5163_ = (_e5162_ < _e132_);
                                                                if _e5163_ {
                                                                    if _e5163_ {
                                                                    } else {
                                                                        phi_11343_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5166_ = readout_params.member[_e5162_];
                                                                    phi_9554_ = _e5166_;
                                                                } else {
                                                                    phi_9554_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5168_ = phi_9554_;
                                                                if _e5023_ {
                                                                    let _e5218_ = ((_e4932_ + (_e4903_ - _e4896_)) * _e4905_);
                                                                    let _e5219_ = (_e5218_ + 3u);
                                                                    let _e5220_ = (_e5219_ < _e128_);
                                                                    if _e5220_ {
                                                                        if _e5220_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5223_ = l2_taps.member[_e5219_];
                                                                        phi_9622_ = _e5223_;
                                                                    } else {
                                                                        phi_9622_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5225_ = phi_9622_;
                                                                    let _e5226_ = (_e5218_ + 4u);
                                                                    let _e5227_ = (_e5226_ < _e128_);
                                                                    if _e5227_ {
                                                                        if _e5227_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5230_ = l2_taps.member[_e5226_];
                                                                        phi_9635_ = _e5230_;
                                                                    } else {
                                                                        phi_9635_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5232_ = phi_9635_;
                                                                    let _e5233_ = (_e5218_ + 5u);
                                                                    let _e5234_ = (_e5233_ < _e128_);
                                                                    if _e5234_ {
                                                                        if _e5234_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5237_ = l2_taps.member[_e5233_];
                                                                        phi_9648_ = _e5237_;
                                                                    } else {
                                                                        phi_9648_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5239_ = phi_9648_;
                                                                    let _e5240_ = (_e4915_ + 6u);
                                                                    let _e5241_ = (_e5240_ < _e132_);
                                                                    if _e5241_ {
                                                                        if _e5241_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5244_ = readout_params.member[_e5240_];
                                                                        phi_9661_ = _e5244_;
                                                                    } else {
                                                                        phi_9661_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5246_ = phi_9661_;
                                                                    let _e5247_ = (_e4915_ + 7u);
                                                                    let _e5248_ = (_e5247_ < _e132_);
                                                                    if _e5248_ {
                                                                        if _e5248_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5251_ = readout_params.member[_e5247_];
                                                                        phi_9674_ = _e5251_;
                                                                    } else {
                                                                        phi_9674_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5253_ = phi_9674_;
                                                                    let _e5254_ = (_e4915_ + 8u);
                                                                    let _e5255_ = (_e5254_ < _e132_);
                                                                    if _e5255_ {
                                                                        if _e5255_ {
                                                                        } else {
                                                                            phi_11343_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5258_ = readout_params.member[_e5254_];
                                                                        phi_9687_ = _e5258_;
                                                                    } else {
                                                                        phi_9687_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5260_ = phi_9687_;
                                                                    phi_9735_ = (((((_e5225_.x * _e5246_.x) + (_e5232_.x * _e5253_.x)) + (_e5239_.x * _e5260_.x)) + (((_e5225_.y * _e5246_.y) + (_e5232_.y * _e5253_.y)) + (_e5239_.y * _e5260_.y))) + ((((_e5225_.z * _e5246_.z) + (_e5232_.z * _e5253_.z)) + (_e5239_.z * _e5260_.z)) + (((_e5225_.w * _e5246_.w) + (_e5232_.w * _e5253_.w)) + (_e5239_.w * _e5260_.w))));
                                                                } else {
                                                                    phi_9735_ = 0f;
                                                                }
                                                                let _e5309_ = phi_9735_;
                                                                let _e5312_ = bitcast<u32>((_e4931_ * (_e5309_ + (((((_e5133_.x * _e5154_.x) + (_e5140_.x * _e5161_.x)) + (_e5147_.x * _e5168_.x)) + (((_e5133_.y * _e5154_.y) + (_e5140_.y * _e5161_.y)) + (_e5147_.y * _e5168_.y))) + ((((_e5133_.z * _e5154_.z) + (_e5140_.z * _e5161_.z)) + (_e5147_.z * _e5168_.z)) + (((_e5133_.w * _e5154_.w) + (_e5140_.w * _e5161_.w)) + (_e5147_.w * _e5168_.w)))))));
                                                                let _e5313_ = (_e5312_ & 2139095040u);
                                                                if (_e5313_ == 2139095040u) {
                                                                    phi_9748_ = true;
                                                                } else {
                                                                    phi_9748_ = (_e5313_ == 0u);
                                                                }
                                                                let _e5317_ = phi_9748_;
                                                                phi_9755_ = (_e4909_ + bitcast<f32>(select(_e5312_, 0u, _e5317_)));
                                                            }
                                                            let _e5322_ = phi_9755_;
                                                            phi_9151_ = (_e4907_ + 1u);
                                                            phi_9154_ = _e5322_;
                                                            phi_9156_ = (_e4911_ + bitcast<f32>(select(_e5118_, 0u, _e5123_)));
                                                        } else {
                                                            phi_9151_ = u32();
                                                            phi_9154_ = f32();
                                                            phi_9156_ = f32();
                                                        }
                                                        let _e5325_ = phi_9151_;
                                                        let _e5327_ = phi_9154_;
                                                        let _e5329_ = phi_9156_;
                                                        phi_9150_ = _e5325_;
                                                        phi_9153_ = _e5327_;
                                                        phi_9155_ = _e5329_;
                                                        phi_11343_ = false;
                                                        if !(_e4912_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5332_ = phi_11343_;
                                                    if _e5332_ {
                                                        break;
                                                    }
                                                    let _e5334_ = local_56_;
                                                    let _e5335_ = bitcast<u32>(_e5334_);
                                                    let _e5336_ = (_e5335_ & 2139095040u);
                                                    if (_e5336_ == 2139095040u) {
                                                        phi_9767_ = true;
                                                    } else {
                                                        phi_9767_ = (_e5336_ == 0u);
                                                    }
                                                    let _e5340_ = phi_9767_;
                                                    let _e5344_ = local_57_;
                                                    let _e5345_ = bitcast<u32>(_e5344_);
                                                    let _e5346_ = (_e5345_ & 2139095040u);
                                                    if (_e5346_ == 2139095040u) {
                                                        phi_9783_ = true;
                                                    } else {
                                                        phi_9783_ = (_e5346_ == 0u);
                                                    }
                                                    let _e5350_ = phi_9783_;
                                                    phi_11406_ = _e5332_;
                                                    phi_9790_ = type_21_(bitcast<f32>(select(_e5335_, 0u, _e5340_)), bitcast<f32>(select(_e5345_, 0u, _e5350_)));
                                                }
                                                let _e5355_ = phi_11406_;
                                                let _e5357_ = phi_9790_;
                                                let _e5360_ = (64u + _e142_);
                                                let _e5361_ = (_e5360_ < 320u);
                                                if _e5361_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e5360_] = _e5357_.member;
                                                if _e4891_ {
                                                } else {
                                                    if _e5361_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e5360_] = _e5357_.member_1_;
                                                }
                                                if _e4897_ {
                                                    if (_e142_ < 64u) {
                                                        if (_e4903_ >= 64u) {
                                                            let _e5366_ = (_e4903_ - 64u);
                                                            if (_e5366_ >= _e145_) {
                                                                phi_11433_ = _e5355_;
                                                                phi_10474_ = type_21_(0f, 0f);
                                                            } else {
                                                                let _e5368_ = select(6u, 3u, _e4891_);
                                                                phi_9834_ = 0u;
                                                                phi_9837_ = 0f;
                                                                phi_9839_ = 0f;
                                                                loop {
                                                                    let _e5370_ = phi_9834_;
                                                                    let _e5372_ = phi_9837_;
                                                                    let _e5374_ = phi_9839_;
                                                                    local_58_ = _e5374_;
                                                                    local_59_ = _e5372_;
                                                                    let _e5375_ = (_e5370_ < _e151_);
                                                                    if _e5375_ {
                                                                        let _e5377_ = ((_e124_.z * _e151_) + _e5370_);
                                                                        let _e5378_ = (_e5377_ * 16u);
                                                                        let _e5379_ = (_e5378_ + 12u);
                                                                        let _e5380_ = (_e5379_ < _e132_);
                                                                        if _e5380_ {
                                                                            if _e5380_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5383_ = readout_params.member[_e5379_];
                                                                            phi_9862_ = _e5383_;
                                                                        } else {
                                                                            phi_9862_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5385_ = phi_9862_;
                                                                        let _e5387_ = bitcast<u32>(_e5385_.x);
                                                                        let _e5388_ = (_e5387_ & 2139095040u);
                                                                        if (_e5388_ == 2139095040u) {
                                                                            phi_9874_ = true;
                                                                        } else {
                                                                            phi_9874_ = (_e5388_ == 0u);
                                                                        }
                                                                        let _e5392_ = phi_9874_;
                                                                        let _e5394_ = bitcast<f32>(select(_e5387_, 0u, _e5392_));
                                                                        let _e5395_ = (_e5377_ * _e145_);
                                                                        let _e5397_ = ((_e5395_ + _e5366_) * _e5368_);
                                                                        let _e5398_ = (_e5397_ < _e130_);
                                                                        if _e5398_ {
                                                                            if _e5398_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5401_ = l4_taps.member[_e5397_];
                                                                            phi_9894_ = _e5401_;
                                                                        } else {
                                                                            phi_9894_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5403_ = phi_9894_;
                                                                        let _e5404_ = (_e5397_ + 1u);
                                                                        let _e5405_ = (_e5404_ < _e130_);
                                                                        if _e5405_ {
                                                                            if _e5405_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5408_ = l4_taps.member[_e5404_];
                                                                            phi_9907_ = _e5408_;
                                                                        } else {
                                                                            phi_9907_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5410_ = phi_9907_;
                                                                        let _e5411_ = (_e5397_ + 2u);
                                                                        let _e5412_ = (_e5411_ < _e130_);
                                                                        if _e5412_ {
                                                                            if _e5412_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5415_ = l4_taps.member[_e5411_];
                                                                            phi_9920_ = _e5415_;
                                                                        } else {
                                                                            phi_9920_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5417_ = phi_9920_;
                                                                        let _e5418_ = (_e5378_ + 3u);
                                                                        let _e5419_ = (_e5418_ < _e132_);
                                                                        if _e5419_ {
                                                                            if _e5419_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5422_ = readout_params.member[_e5418_];
                                                                            phi_9933_ = _e5422_;
                                                                        } else {
                                                                            phi_9933_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5424_ = phi_9933_;
                                                                        let _e5425_ = (_e5378_ + 4u);
                                                                        let _e5426_ = (_e5425_ < _e132_);
                                                                        if _e5426_ {
                                                                            if _e5426_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5429_ = readout_params.member[_e5425_];
                                                                            phi_9946_ = _e5429_;
                                                                        } else {
                                                                            phi_9946_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5431_ = phi_9946_;
                                                                        let _e5432_ = (_e5378_ + 5u);
                                                                        let _e5433_ = (_e5432_ < _e132_);
                                                                        if _e5433_ {
                                                                            if _e5433_ {
                                                                            } else {
                                                                                phi_11382_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5436_ = readout_params.member[_e5432_];
                                                                            phi_9959_ = _e5436_;
                                                                        } else {
                                                                            phi_9959_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5438_ = phi_9959_;
                                                                        let _e5486_ = (_e5366_ >= _e4896_);
                                                                        if _e5486_ {
                                                                            let _e5489_ = ((_e5395_ + (_e5366_ - _e4896_)) * _e5368_);
                                                                            let _e5490_ = (_e5489_ < _e128_);
                                                                            if _e5490_ {
                                                                                if _e5490_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5493_ = l2_taps.member[_e5489_];
                                                                                phi_10026_ = _e5493_;
                                                                            } else {
                                                                                phi_10026_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5495_ = phi_10026_;
                                                                            let _e5496_ = (_e5489_ + 1u);
                                                                            let _e5497_ = (_e5496_ < _e128_);
                                                                            if _e5497_ {
                                                                                if _e5497_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5500_ = l2_taps.member[_e5496_];
                                                                                phi_10039_ = _e5500_;
                                                                            } else {
                                                                                phi_10039_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5502_ = phi_10039_;
                                                                            let _e5503_ = (_e5489_ + 2u);
                                                                            let _e5504_ = (_e5503_ < _e128_);
                                                                            if _e5504_ {
                                                                                if _e5504_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5507_ = l2_taps.member[_e5503_];
                                                                                phi_10052_ = _e5507_;
                                                                            } else {
                                                                                phi_10052_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5509_ = phi_10052_;
                                                                            let _e5510_ = (_e5378_ < _e132_);
                                                                            if _e5510_ {
                                                                                if _e5510_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5513_ = readout_params.member[_e5378_];
                                                                                phi_10064_ = _e5513_;
                                                                            } else {
                                                                                phi_10064_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5515_ = phi_10064_;
                                                                            let _e5516_ = (_e5378_ + 1u);
                                                                            let _e5517_ = (_e5516_ < _e132_);
                                                                            if _e5517_ {
                                                                                if _e5517_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5520_ = readout_params.member[_e5516_];
                                                                                phi_10077_ = _e5520_;
                                                                            } else {
                                                                                phi_10077_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5522_ = phi_10077_;
                                                                            let _e5523_ = (_e5378_ + 2u);
                                                                            let _e5524_ = (_e5523_ < _e132_);
                                                                            if _e5524_ {
                                                                                if _e5524_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5527_ = readout_params.member[_e5523_];
                                                                                phi_10090_ = _e5527_;
                                                                            } else {
                                                                                phi_10090_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5529_ = phi_10090_;
                                                                            phi_10138_ = (((((_e5495_.x * _e5515_.x) + (_e5502_.x * _e5522_.x)) + (_e5509_.x * _e5529_.x)) + (((_e5495_.y * _e5515_.y) + (_e5502_.y * _e5522_.y)) + (_e5509_.y * _e5529_.y))) + ((((_e5495_.z * _e5515_.z) + (_e5502_.z * _e5522_.z)) + (_e5509_.z * _e5529_.z)) + (((_e5495_.w * _e5515_.w) + (_e5502_.w * _e5522_.w)) + (_e5509_.w * _e5529_.w))));
                                                                        } else {
                                                                            phi_10138_ = 0f;
                                                                        }
                                                                        let _e5578_ = phi_10138_;
                                                                        let _e5581_ = bitcast<u32>((_e5394_ * (_e5578_ + (((((_e5403_.x * _e5424_.x) + (_e5410_.x * _e5431_.x)) + (_e5417_.x * _e5438_.x)) + (((_e5403_.y * _e5424_.y) + (_e5410_.y * _e5431_.y)) + (_e5417_.y * _e5438_.y))) + ((((_e5403_.z * _e5424_.z) + (_e5410_.z * _e5431_.z)) + (_e5417_.z * _e5438_.z)) + (((_e5403_.w * _e5424_.w) + (_e5410_.w * _e5431_.w)) + (_e5417_.w * _e5438_.w)))))));
                                                                        let _e5582_ = (_e5581_ & 2139095040u);
                                                                        if (_e5582_ == 2139095040u) {
                                                                            phi_10151_ = true;
                                                                        } else {
                                                                            phi_10151_ = (_e5582_ == 0u);
                                                                        }
                                                                        let _e5586_ = phi_10151_;
                                                                        if _e4891_ {
                                                                            phi_10439_ = _e5372_;
                                                                        } else {
                                                                            let _e5590_ = (_e5397_ + 3u);
                                                                            let _e5591_ = (_e5590_ < _e130_);
                                                                            if _e5591_ {
                                                                                if _e5591_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5594_ = l4_taps.member[_e5590_];
                                                                                phi_10173_ = _e5594_;
                                                                            } else {
                                                                                phi_10173_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5596_ = phi_10173_;
                                                                            let _e5597_ = (_e5397_ + 4u);
                                                                            let _e5598_ = (_e5597_ < _e130_);
                                                                            if _e5598_ {
                                                                                if _e5598_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5601_ = l4_taps.member[_e5597_];
                                                                                phi_10186_ = _e5601_;
                                                                            } else {
                                                                                phi_10186_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5603_ = phi_10186_;
                                                                            let _e5604_ = (_e5397_ + 5u);
                                                                            let _e5605_ = (_e5604_ < _e130_);
                                                                            if _e5605_ {
                                                                                if _e5605_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5608_ = l4_taps.member[_e5604_];
                                                                                phi_10199_ = _e5608_;
                                                                            } else {
                                                                                phi_10199_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5610_ = phi_10199_;
                                                                            let _e5611_ = (_e5378_ + 9u);
                                                                            let _e5612_ = (_e5611_ < _e132_);
                                                                            if _e5612_ {
                                                                                if _e5612_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5615_ = readout_params.member[_e5611_];
                                                                                phi_10212_ = _e5615_;
                                                                            } else {
                                                                                phi_10212_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5617_ = phi_10212_;
                                                                            let _e5618_ = (_e5378_ + 10u);
                                                                            let _e5619_ = (_e5618_ < _e132_);
                                                                            if _e5619_ {
                                                                                if _e5619_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5622_ = readout_params.member[_e5618_];
                                                                                phi_10225_ = _e5622_;
                                                                            } else {
                                                                                phi_10225_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5624_ = phi_10225_;
                                                                            let _e5625_ = (_e5378_ + 11u);
                                                                            let _e5626_ = (_e5625_ < _e132_);
                                                                            if _e5626_ {
                                                                                if _e5626_ {
                                                                                } else {
                                                                                    phi_11382_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5629_ = readout_params.member[_e5625_];
                                                                                phi_10238_ = _e5629_;
                                                                            } else {
                                                                                phi_10238_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5631_ = phi_10238_;
                                                                            if _e5486_ {
                                                                                let _e5681_ = ((_e5395_ + (_e5366_ - _e4896_)) * _e5368_);
                                                                                let _e5682_ = (_e5681_ + 3u);
                                                                                let _e5683_ = (_e5682_ < _e128_);
                                                                                if _e5683_ {
                                                                                    if _e5683_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5686_ = l2_taps.member[_e5682_];
                                                                                    phi_10306_ = _e5686_;
                                                                                } else {
                                                                                    phi_10306_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5688_ = phi_10306_;
                                                                                let _e5689_ = (_e5681_ + 4u);
                                                                                let _e5690_ = (_e5689_ < _e128_);
                                                                                if _e5690_ {
                                                                                    if _e5690_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5693_ = l2_taps.member[_e5689_];
                                                                                    phi_10319_ = _e5693_;
                                                                                } else {
                                                                                    phi_10319_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5695_ = phi_10319_;
                                                                                let _e5696_ = (_e5681_ + 5u);
                                                                                let _e5697_ = (_e5696_ < _e128_);
                                                                                if _e5697_ {
                                                                                    if _e5697_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5700_ = l2_taps.member[_e5696_];
                                                                                    phi_10332_ = _e5700_;
                                                                                } else {
                                                                                    phi_10332_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5702_ = phi_10332_;
                                                                                let _e5703_ = (_e5378_ + 6u);
                                                                                let _e5704_ = (_e5703_ < _e132_);
                                                                                if _e5704_ {
                                                                                    if _e5704_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5707_ = readout_params.member[_e5703_];
                                                                                    phi_10345_ = _e5707_;
                                                                                } else {
                                                                                    phi_10345_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5709_ = phi_10345_;
                                                                                let _e5710_ = (_e5378_ + 7u);
                                                                                let _e5711_ = (_e5710_ < _e132_);
                                                                                if _e5711_ {
                                                                                    if _e5711_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5714_ = readout_params.member[_e5710_];
                                                                                    phi_10358_ = _e5714_;
                                                                                } else {
                                                                                    phi_10358_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5716_ = phi_10358_;
                                                                                let _e5717_ = (_e5378_ + 8u);
                                                                                let _e5718_ = (_e5717_ < _e132_);
                                                                                if _e5718_ {
                                                                                    if _e5718_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5721_ = readout_params.member[_e5717_];
                                                                                    phi_10371_ = _e5721_;
                                                                                } else {
                                                                                    phi_10371_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5723_ = phi_10371_;
                                                                                phi_10419_ = (((((_e5688_.x * _e5709_.x) + (_e5695_.x * _e5716_.x)) + (_e5702_.x * _e5723_.x)) + (((_e5688_.y * _e5709_.y) + (_e5695_.y * _e5716_.y)) + (_e5702_.y * _e5723_.y))) + ((((_e5688_.z * _e5709_.z) + (_e5695_.z * _e5716_.z)) + (_e5702_.z * _e5723_.z)) + (((_e5688_.w * _e5709_.w) + (_e5695_.w * _e5716_.w)) + (_e5702_.w * _e5723_.w))));
                                                                            } else {
                                                                                phi_10419_ = 0f;
                                                                            }
                                                                            let _e5772_ = phi_10419_;
                                                                            let _e5775_ = bitcast<u32>((_e5394_ * (_e5772_ + (((((_e5596_.x * _e5617_.x) + (_e5603_.x * _e5624_.x)) + (_e5610_.x * _e5631_.x)) + (((_e5596_.y * _e5617_.y) + (_e5603_.y * _e5624_.y)) + (_e5610_.y * _e5631_.y))) + ((((_e5596_.z * _e5617_.z) + (_e5603_.z * _e5624_.z)) + (_e5610_.z * _e5631_.z)) + (((_e5596_.w * _e5617_.w) + (_e5603_.w * _e5624_.w)) + (_e5610_.w * _e5631_.w)))))));
                                                                            let _e5776_ = (_e5775_ & 2139095040u);
                                                                            if (_e5776_ == 2139095040u) {
                                                                                phi_10432_ = true;
                                                                            } else {
                                                                                phi_10432_ = (_e5776_ == 0u);
                                                                            }
                                                                            let _e5780_ = phi_10432_;
                                                                            phi_10439_ = (_e5372_ + bitcast<f32>(select(_e5775_, 0u, _e5780_)));
                                                                        }
                                                                        let _e5785_ = phi_10439_;
                                                                        phi_9835_ = (_e5370_ + 1u);
                                                                        phi_9838_ = _e5785_;
                                                                        phi_9840_ = (_e5374_ + bitcast<f32>(select(_e5581_, 0u, _e5586_)));
                                                                    } else {
                                                                        phi_9835_ = u32();
                                                                        phi_9838_ = f32();
                                                                        phi_9840_ = f32();
                                                                    }
                                                                    let _e5788_ = phi_9835_;
                                                                    let _e5790_ = phi_9838_;
                                                                    let _e5792_ = phi_9840_;
                                                                    phi_9834_ = _e5788_;
                                                                    phi_9837_ = _e5790_;
                                                                    phi_9839_ = _e5792_;
                                                                    phi_11382_ = _e5355_;
                                                                    if !(_e5375_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5795_ = phi_11382_;
                                                                if _e5795_ {
                                                                    break;
                                                                }
                                                                let _e5797_ = local_58_;
                                                                let _e5798_ = bitcast<u32>(_e5797_);
                                                                let _e5799_ = (_e5798_ & 2139095040u);
                                                                if (_e5799_ == 2139095040u) {
                                                                    phi_10451_ = true;
                                                                } else {
                                                                    phi_10451_ = (_e5799_ == 0u);
                                                                }
                                                                let _e5803_ = phi_10451_;
                                                                let _e5807_ = local_59_;
                                                                let _e5808_ = bitcast<u32>(_e5807_);
                                                                let _e5809_ = (_e5808_ & 2139095040u);
                                                                if (_e5809_ == 2139095040u) {
                                                                    phi_10467_ = true;
                                                                } else {
                                                                    phi_10467_ = (_e5809_ == 0u);
                                                                }
                                                                let _e5813_ = phi_10467_;
                                                                phi_11433_ = _e5795_;
                                                                phi_10474_ = type_21_(bitcast<f32>(select(_e5798_, 0u, _e5803_)), bitcast<f32>(select(_e5808_, 0u, _e5813_)));
                                                            }
                                                            let _e5818_ = phi_11433_;
                                                            let _e5820_ = phi_10474_;
                                                            phi_11432_ = _e5818_;
                                                            phi_10479_ = _e5820_;
                                                        } else {
                                                            phi_11432_ = _e5355_;
                                                            phi_10479_ = type_21_(0f, 0f);
                                                        }
                                                        let _e5822_ = phi_11432_;
                                                        let _e5824_ = phi_10479_;
                                                        let _e5827_ = (_e142_ < 320u);
                                                        if _e5827_ {
                                                        } else {
                                                            break;
                                                        }
                                                        buf_l[_e142_] = _e5824_.member;
                                                        if _e4891_ {
                                                        } else {
                                                            if _e5827_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e142_] = _e5824_.member_1_;
                                                        }
                                                        phi_11430_ = _e5822_;
                                                    } else {
                                                        phi_11430_ = _e5355_;
                                                    }
                                                    let _e5831_ = phi_11430_;
                                                    phi_11429_ = _e5831_;
                                                } else {
                                                    phi_11429_ = _e5355_;
                                                }
                                                let _e5833_ = phi_11429_;
                                                workgroupBarrier();
                                                if _e4897_ {
                                                    if (_e142_ < 128u) {
                                                        let _e5837_ = ((_e4900_ >> bitcast<u32>(1i)) + _e142_);
                                                        if (_e5837_ < _e148_) {
                                                            let _e5840_ = (_e142_ << bitcast<u32>(1i));
                                                            let _e5841_ = (64u + _e5840_);
                                                            let _e5842_ = (_e4894_ == 1u);
                                                            if _e5842_ {
                                                                local_3_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e5843_ = (_e5840_ + 49u);
                                                                if (_e5843_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5846_ = buf_l[_e5843_];
                                                                let _e5849_ = local_3_[0];
                                                                if (_e5841_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5852_ = buf_l[_e5841_];
                                                                let _e5853_ = (_e5840_ + 34u);
                                                                if (_e5853_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5856_ = buf_l[_e5853_];
                                                                phi_10546_ = 1u;
                                                                phi_10549_ = ((0.5f * _e5846_) + (_e5849_ * (_e5852_ + _e5856_)));
                                                                loop {
                                                                    let _e5861_ = phi_10546_;
                                                                    let _e5863_ = phi_10549_;
                                                                    local_60_ = _e5863_;
                                                                    let _e5864_ = (_e5861_ < 8u);
                                                                    if _e5864_ {
                                                                        if _e5864_ {
                                                                        } else {
                                                                            phi_11441_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5866_ = local_3_[_e5861_];
                                                                        let _e5867_ = (2u * _e5861_);
                                                                        let _e5868_ = (_e5841_ - _e5867_);
                                                                        if (_e5868_ < 320u) {
                                                                        } else {
                                                                            phi_11441_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5871_ = buf_l[_e5868_];
                                                                        let _e5873_ = (_e5841_ - (30u - _e5867_));
                                                                        if (_e5873_ < 320u) {
                                                                        } else {
                                                                            phi_11441_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5876_ = buf_l[_e5873_];
                                                                        phi_10547_ = (_e5861_ + 1u);
                                                                        phi_10550_ = (_e5863_ + (_e5866_ * (_e5871_ + _e5876_)));
                                                                    } else {
                                                                        phi_10547_ = u32();
                                                                        phi_10550_ = f32();
                                                                    }
                                                                    let _e5882_ = phi_10547_;
                                                                    let _e5884_ = phi_10550_;
                                                                    phi_10546_ = _e5882_;
                                                                    phi_10549_ = _e5884_;
                                                                    phi_11441_ = _e5833_;
                                                                    if !(_e5864_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5887_ = phi_11441_;
                                                                if _e5887_ {
                                                                    break;
                                                                }
                                                                let _e5889_ = local_60_;
                                                                let _e5890_ = bitcast<u32>(_e5889_);
                                                                let _e5891_ = (_e5890_ & 2139095040u);
                                                                if (_e5891_ == 2139095040u) {
                                                                    phi_10597_ = true;
                                                                } else {
                                                                    phi_10597_ = (_e5891_ == 0u);
                                                                }
                                                                let _e5895_ = phi_10597_;
                                                                phi_11447_ = _e5887_;
                                                                phi_10810_ = bitcast<f32>(select(_e5890_, 0u, _e5895_));
                                                            } else {
                                                                if (_e4894_ == 2u) {
                                                                    local_4_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e5899_ = (_e5840_ + 33u);
                                                                    if (_e5899_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5902_ = buf_l[_e5899_];
                                                                    let _e5905_ = local_4_[0];
                                                                    if (_e5841_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5908_ = buf_l[_e5841_];
                                                                    let _e5909_ = (_e5840_ + 2u);
                                                                    if (_e5909_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5912_ = buf_l[_e5909_];
                                                                    phi_10637_ = 1u;
                                                                    phi_10640_ = ((0.5f * _e5902_) + (_e5905_ * (_e5908_ + _e5912_)));
                                                                    loop {
                                                                        let _e5917_ = phi_10637_;
                                                                        let _e5919_ = phi_10640_;
                                                                        local_61_ = _e5919_;
                                                                        let _e5920_ = (_e5917_ < 16u);
                                                                        if _e5920_ {
                                                                            if _e5920_ {
                                                                            } else {
                                                                                phi_11438_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5922_ = local_4_[_e5917_];
                                                                            let _e5923_ = (2u * _e5917_);
                                                                            let _e5924_ = (_e5841_ - _e5923_);
                                                                            if (_e5924_ < 320u) {
                                                                            } else {
                                                                                phi_11438_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5927_ = buf_l[_e5924_];
                                                                            let _e5929_ = (_e5841_ - (62u - _e5923_));
                                                                            if (_e5929_ < 320u) {
                                                                            } else {
                                                                                phi_11438_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5932_ = buf_l[_e5929_];
                                                                            phi_10638_ = (_e5917_ + 1u);
                                                                            phi_10641_ = (_e5919_ + (_e5922_ * (_e5927_ + _e5932_)));
                                                                        } else {
                                                                            phi_10638_ = u32();
                                                                            phi_10641_ = f32();
                                                                        }
                                                                        let _e5938_ = phi_10638_;
                                                                        let _e5940_ = phi_10641_;
                                                                        phi_10637_ = _e5938_;
                                                                        phi_10640_ = _e5940_;
                                                                        phi_11438_ = _e5833_;
                                                                        if !(_e5920_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5943_ = phi_11438_;
                                                                    if _e5943_ {
                                                                        break;
                                                                    }
                                                                    let _e5945_ = local_61_;
                                                                    let _e5946_ = bitcast<u32>(_e5945_);
                                                                    let _e5947_ = (_e5946_ & 2139095040u);
                                                                    if (_e5947_ == 2139095040u) {
                                                                        phi_10688_ = true;
                                                                    } else {
                                                                        phi_10688_ = (_e5947_ == 0u);
                                                                    }
                                                                    let _e5951_ = phi_10688_;
                                                                    phi_11450_ = _e5943_;
                                                                    phi_10809_ = bitcast<f32>(select(_e5946_, 0u, _e5951_));
                                                                } else {
                                                                    if _e4895_ {
                                                                        local_5_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e5954_ = (_e5840_ + 53u);
                                                                        if (_e5954_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5957_ = buf_l[_e5954_];
                                                                        let _e5960_ = local_5_[0];
                                                                        if (_e5841_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5963_ = buf_l[_e5841_];
                                                                        let _e5964_ = (_e5840_ + 42u);
                                                                        if (_e5964_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5967_ = buf_l[_e5964_];
                                                                        phi_10728_ = 1u;
                                                                        phi_10731_ = ((0.5f * _e5957_) + (_e5960_ * (_e5963_ + _e5967_)));
                                                                        loop {
                                                                            let _e5972_ = phi_10728_;
                                                                            let _e5974_ = phi_10731_;
                                                                            local_62_ = _e5974_;
                                                                            let _e5975_ = (_e5972_ < 6u);
                                                                            if _e5975_ {
                                                                                if _e5975_ {
                                                                                } else {
                                                                                    phi_11426_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5977_ = local_5_[_e5972_];
                                                                                let _e5978_ = (2u * _e5972_);
                                                                                let _e5979_ = (_e5841_ - _e5978_);
                                                                                if (_e5979_ < 320u) {
                                                                                } else {
                                                                                    phi_11426_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5982_ = buf_l[_e5979_];
                                                                                let _e5984_ = (_e5841_ - (22u - _e5978_));
                                                                                if (_e5984_ < 320u) {
                                                                                } else {
                                                                                    phi_11426_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5987_ = buf_l[_e5984_];
                                                                                phi_10729_ = (_e5972_ + 1u);
                                                                                phi_10732_ = (_e5974_ + (_e5977_ * (_e5982_ + _e5987_)));
                                                                            } else {
                                                                                phi_10729_ = u32();
                                                                                phi_10732_ = f32();
                                                                            }
                                                                            let _e5993_ = phi_10729_;
                                                                            let _e5995_ = phi_10732_;
                                                                            phi_10728_ = _e5993_;
                                                                            phi_10731_ = _e5995_;
                                                                            phi_11426_ = _e5833_;
                                                                            if !(_e5975_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e5998_ = phi_11426_;
                                                                        if _e5998_ {
                                                                            break;
                                                                        }
                                                                        let _e6000_ = local_62_;
                                                                        let _e6001_ = bitcast<u32>(_e6000_);
                                                                        let _e6002_ = (_e6001_ & 2139095040u);
                                                                        if (_e6002_ == 2139095040u) {
                                                                            phi_10779_ = true;
                                                                        } else {
                                                                            phi_10779_ = (_e6002_ == 0u);
                                                                        }
                                                                        let _e6006_ = phi_10779_;
                                                                        phi_11453_ = _e5998_;
                                                                        phi_10808_ = bitcast<f32>(select(_e6001_, 0u, _e6006_));
                                                                    } else {
                                                                        if (_e5841_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6011_ = buf_l[_e5841_];
                                                                        let _e6012_ = bitcast<u32>(_e6011_);
                                                                        let _e6013_ = (_e6012_ & 2139095040u);
                                                                        if (_e6013_ == 2139095040u) {
                                                                            phi_10802_ = true;
                                                                        } else {
                                                                            phi_10802_ = (_e6013_ == 0u);
                                                                        }
                                                                        let _e6017_ = phi_10802_;
                                                                        phi_11453_ = _e5833_;
                                                                        phi_10808_ = bitcast<f32>(select(_e6012_, 0u, _e6017_));
                                                                    }
                                                                    let _e6021_ = phi_11453_;
                                                                    let _e6023_ = phi_10808_;
                                                                    phi_11450_ = _e6021_;
                                                                    phi_10809_ = _e6023_;
                                                                }
                                                                let _e6025_ = phi_11450_;
                                                                let _e6027_ = phi_10809_;
                                                                phi_11447_ = _e6025_;
                                                                phi_10810_ = _e6027_;
                                                            }
                                                            let _e6029_ = phi_11447_;
                                                            let _e6031_ = phi_10810_;
                                                            if _e4891_ {
                                                                let _e6033_ = ((_e124_.z * _e148_) + _e5837_);
                                                                let _e6034_ = (_e6033_ < _e136_);
                                                                if _e6034_ {
                                                                    if _e6034_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6033_] = _e6031_;
                                                                }
                                                            } else {
                                                                if _e5842_ {
                                                                    local = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e6037_ = (_e5840_ + 49u);
                                                                    if (_e6037_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6040_ = buf_r[_e6037_];
                                                                    let _e6043_ = local[0];
                                                                    if (_e5841_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6046_ = buf_r[_e5841_];
                                                                    let _e6047_ = (_e5840_ + 34u);
                                                                    if (_e6047_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6050_ = buf_r[_e6047_];
                                                                    phi_10860_ = 1u;
                                                                    phi_10863_ = ((0.5f * _e6040_) + (_e6043_ * (_e6046_ + _e6050_)));
                                                                    loop {
                                                                        let _e6055_ = phi_10860_;
                                                                        let _e6057_ = phi_10863_;
                                                                        local_63_ = _e6057_;
                                                                        let _e6058_ = (_e6055_ < 8u);
                                                                        if _e6058_ {
                                                                            if _e6058_ {
                                                                            } else {
                                                                                phi_11461_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6060_ = local[_e6055_];
                                                                            let _e6061_ = (2u * _e6055_);
                                                                            let _e6062_ = (_e5841_ - _e6061_);
                                                                            if (_e6062_ < 320u) {
                                                                            } else {
                                                                                phi_11461_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6065_ = buf_r[_e6062_];
                                                                            let _e6067_ = (_e5841_ - (30u - _e6061_));
                                                                            if (_e6067_ < 320u) {
                                                                            } else {
                                                                                phi_11461_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6070_ = buf_r[_e6067_];
                                                                            phi_10861_ = (_e6055_ + 1u);
                                                                            phi_10864_ = (_e6057_ + (_e6060_ * (_e6065_ + _e6070_)));
                                                                        } else {
                                                                            phi_10861_ = u32();
                                                                            phi_10864_ = f32();
                                                                        }
                                                                        let _e6076_ = phi_10861_;
                                                                        let _e6078_ = phi_10864_;
                                                                        phi_10860_ = _e6076_;
                                                                        phi_10863_ = _e6078_;
                                                                        phi_11461_ = _e6029_;
                                                                        if !(_e6058_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e6081_ = phi_11461_;
                                                                    if _e6081_ {
                                                                        break;
                                                                    }
                                                                    let _e6083_ = local_63_;
                                                                    let _e6084_ = bitcast<u32>(_e6083_);
                                                                    let _e6085_ = (_e6084_ & 2139095040u);
                                                                    if (_e6085_ == 2139095040u) {
                                                                        phi_10911_ = true;
                                                                    } else {
                                                                        phi_10911_ = (_e6085_ == 0u);
                                                                    }
                                                                    let _e6089_ = phi_10911_;
                                                                    phi_11124_ = bitcast<f32>(select(_e6084_, 0u, _e6089_));
                                                                } else {
                                                                    if (_e4894_ == 2u) {
                                                                        local_1_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e6093_ = (_e5840_ + 33u);
                                                                        if (_e6093_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6096_ = buf_r[_e6093_];
                                                                        let _e6099_ = local_1_[0];
                                                                        if (_e5841_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6102_ = buf_r[_e5841_];
                                                                        let _e6103_ = (_e5840_ + 2u);
                                                                        if (_e6103_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6106_ = buf_r[_e6103_];
                                                                        phi_10951_ = 1u;
                                                                        phi_10954_ = ((0.5f * _e6096_) + (_e6099_ * (_e6102_ + _e6106_)));
                                                                        loop {
                                                                            let _e6111_ = phi_10951_;
                                                                            let _e6113_ = phi_10954_;
                                                                            local_64_ = _e6113_;
                                                                            let _e6114_ = (_e6111_ < 16u);
                                                                            if _e6114_ {
                                                                                if _e6114_ {
                                                                                } else {
                                                                                    phi_11458_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6116_ = local_1_[_e6111_];
                                                                                let _e6117_ = (2u * _e6111_);
                                                                                let _e6118_ = (_e5841_ - _e6117_);
                                                                                if (_e6118_ < 320u) {
                                                                                } else {
                                                                                    phi_11458_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6121_ = buf_r[_e6118_];
                                                                                let _e6123_ = (_e5841_ - (62u - _e6117_));
                                                                                if (_e6123_ < 320u) {
                                                                                } else {
                                                                                    phi_11458_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6126_ = buf_r[_e6123_];
                                                                                phi_10952_ = (_e6111_ + 1u);
                                                                                phi_10955_ = (_e6113_ + (_e6116_ * (_e6121_ + _e6126_)));
                                                                            } else {
                                                                                phi_10952_ = u32();
                                                                                phi_10955_ = f32();
                                                                            }
                                                                            let _e6132_ = phi_10952_;
                                                                            let _e6134_ = phi_10955_;
                                                                            phi_10951_ = _e6132_;
                                                                            phi_10954_ = _e6134_;
                                                                            phi_11458_ = _e6029_;
                                                                            if !(_e6114_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e6137_ = phi_11458_;
                                                                        if _e6137_ {
                                                                            break;
                                                                        }
                                                                        let _e6139_ = local_64_;
                                                                        let _e6140_ = bitcast<u32>(_e6139_);
                                                                        let _e6141_ = (_e6140_ & 2139095040u);
                                                                        if (_e6141_ == 2139095040u) {
                                                                            phi_11002_ = true;
                                                                        } else {
                                                                            phi_11002_ = (_e6141_ == 0u);
                                                                        }
                                                                        let _e6145_ = phi_11002_;
                                                                        phi_11123_ = bitcast<f32>(select(_e6140_, 0u, _e6145_));
                                                                    } else {
                                                                        if _e4895_ {
                                                                            local_2_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e6148_ = (_e5840_ + 53u);
                                                                            if (_e6148_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6151_ = buf_r[_e6148_];
                                                                            let _e6154_ = local_2_[0];
                                                                            if (_e5841_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6157_ = buf_r[_e5841_];
                                                                            let _e6158_ = (_e5840_ + 42u);
                                                                            if (_e6158_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6161_ = buf_r[_e6158_];
                                                                            phi_11042_ = 1u;
                                                                            phi_11045_ = ((0.5f * _e6151_) + (_e6154_ * (_e6157_ + _e6161_)));
                                                                            loop {
                                                                                let _e6166_ = phi_11042_;
                                                                                let _e6168_ = phi_11045_;
                                                                                local_65_ = _e6168_;
                                                                                let _e6169_ = (_e6166_ < 6u);
                                                                                if _e6169_ {
                                                                                    if _e6169_ {
                                                                                    } else {
                                                                                        phi_11444_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6171_ = local_2_[_e6166_];
                                                                                    let _e6172_ = (2u * _e6166_);
                                                                                    let _e6173_ = (_e5841_ - _e6172_);
                                                                                    if (_e6173_ < 320u) {
                                                                                    } else {
                                                                                        phi_11444_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6176_ = buf_r[_e6173_];
                                                                                    let _e6178_ = (_e5841_ - (22u - _e6172_));
                                                                                    if (_e6178_ < 320u) {
                                                                                    } else {
                                                                                        phi_11444_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6181_ = buf_r[_e6178_];
                                                                                    phi_11043_ = (_e6166_ + 1u);
                                                                                    phi_11046_ = (_e6168_ + (_e6171_ * (_e6176_ + _e6181_)));
                                                                                } else {
                                                                                    phi_11043_ = u32();
                                                                                    phi_11046_ = f32();
                                                                                }
                                                                                let _e6187_ = phi_11043_;
                                                                                let _e6189_ = phi_11046_;
                                                                                phi_11042_ = _e6187_;
                                                                                phi_11045_ = _e6189_;
                                                                                phi_11444_ = _e6029_;
                                                                                if !(_e6169_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e6192_ = phi_11444_;
                                                                            if _e6192_ {
                                                                                break;
                                                                            }
                                                                            let _e6194_ = local_65_;
                                                                            let _e6195_ = bitcast<u32>(_e6194_);
                                                                            let _e6196_ = (_e6195_ & 2139095040u);
                                                                            if (_e6196_ == 2139095040u) {
                                                                                phi_11093_ = true;
                                                                            } else {
                                                                                phi_11093_ = (_e6196_ == 0u);
                                                                            }
                                                                            let _e6200_ = phi_11093_;
                                                                            phi_11122_ = bitcast<f32>(select(_e6195_, 0u, _e6200_));
                                                                        } else {
                                                                            if (_e5841_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6205_ = buf_r[_e5841_];
                                                                            let _e6206_ = bitcast<u32>(_e6205_);
                                                                            let _e6207_ = (_e6206_ & 2139095040u);
                                                                            if (_e6207_ == 2139095040u) {
                                                                                phi_11116_ = true;
                                                                            } else {
                                                                                phi_11116_ = (_e6207_ == 0u);
                                                                            }
                                                                            let _e6211_ = phi_11116_;
                                                                            phi_11122_ = bitcast<f32>(select(_e6206_, 0u, _e6211_));
                                                                        }
                                                                        let _e6215_ = phi_11122_;
                                                                        phi_11123_ = _e6215_;
                                                                    }
                                                                    let _e6217_ = phi_11123_;
                                                                    phi_11124_ = _e6217_;
                                                                }
                                                                let _e6219_ = phi_11124_;
                                                                let _e6222_ = (((_e124_.z * _e148_) + _e5837_) * 2u);
                                                                let _e6223_ = (_e6222_ < _e136_);
                                                                if _e6223_ {
                                                                    if _e6223_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6222_] = _e6031_;
                                                                }
                                                                let _e6226_ = (_e6222_ + 1u);
                                                                let _e6227_ = (_e6226_ < _e136_);
                                                                if _e6227_ {
                                                                    if _e6227_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6226_] = _e6219_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    if (_e4903_ < _e148_) {
                                                        if _e5361_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e6231_ = buf_l[_e5360_];
                                                        if _e4891_ {
                                                            let _e6233_ = ((_e124_.z * _e148_) + _e4903_);
                                                            let _e6234_ = (_e6233_ < _e136_);
                                                            if _e6234_ {
                                                                if _e6234_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6233_] = _e6231_;
                                                            }
                                                        } else {
                                                            if _e5361_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e6238_ = buf_r[_e5360_];
                                                            let _e6241_ = (((_e124_.z * _e148_) + _e4903_) * 2u);
                                                            let _e6242_ = (_e6241_ < _e136_);
                                                            if _e6242_ {
                                                                if _e6242_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6241_] = _e6231_;
                                                            }
                                                            let _e6245_ = (_e6241_ + 1u);
                                                            let _e6246_ = (_e6245_ < _e136_);
                                                            if _e6246_ {
                                                                if _e6246_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6245_] = _e6238_;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn readout_downsample_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    sg_lid_1_ = sg_lid;
    function_();
    return;
}
