struct type_6_ {
    member: array<vec4<f32>>,
}

struct type_13_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_14_ {
    member: type_13_,
}

struct type_19_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_20_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;
@group(0) @binding(5) 
var<storage, read_write> outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> aux_outputs: type_6_;

fn function_() {
    var phi_187_: vec4<f32>;
    var phi_200_: vec4<f32>;
    var phi_213_: vec4<f32>;
    var phi_226_: vec4<f32>;
    var phi_239_: vec4<f32>;
    var phi_252_: vec4<f32>;
    var phi_265_: vec4<f32>;
    var phi_278_: vec4<f32>;
    var phi_291_: vec4<f32>;
    var phi_304_: vec4<f32>;
    var phi_317_: vec4<f32>;
    var phi_330_: vec4<f32>;
    var phi_343_: vec4<f32>;
    var phi_357_: vec4<f32>;
    var phi_370_: vec4<f32>;
    var phi_383_: vec4<f32>;
    var phi_396_: vec4<f32>;
    var phi_409_: vec4<f32>;
    var phi_422_: vec4<f32>;
    var phi_463_: vec4<f32>;
    var phi_476_: vec4<f32>;
    var phi_489_: vec4<f32>;
    var phi_502_: vec4<f32>;
    var phi_7936_: bool;
    var phi_504_: vec4<f32>;
    var phi_507_: vec4<f32>;
    var phi_509_: vec4<f32>;
    var phi_511_: vec4<f32>;
    var phi_513_: u32;
    var phi_534_: u32;
    var phi_556_: bool;
    var phi_573_: bool;
    var phi_590_: bool;
    var phi_607_: bool;
    var phi_636_: bool;
    var phi_653_: bool;
    var phi_670_: bool;
    var phi_687_: bool;
    var phi_741_: bool;
    var phi_758_: bool;
    var phi_775_: bool;
    var phi_792_: bool;
    var phi_821_: bool;
    var phi_838_: bool;
    var phi_855_: bool;
    var phi_872_: bool;
    var phi_1412_: vec4<f32>;
    var phi_1424_: bool;
    var phi_1441_: bool;
    var phi_1458_: bool;
    var phi_1475_: bool;
    var phi_1497_: vec4<f32>;
    var phi_1509_: bool;
    var phi_1526_: bool;
    var phi_1543_: bool;
    var phi_1560_: bool;
    var phi_1567_: vec4<f32>;
    var phi_912_: vec4<f32>;
    var phi_928_: vec4<f32>;
    var phi_929_: vec4<f32>;
    var phi_1093_: bool;
    var phi_1110_: bool;
    var phi_1127_: bool;
    var phi_1144_: bool;
    var phi_1161_: bool;
    var phi_1178_: bool;
    var phi_1274_: bool;
    var phi_1290_: bool;
    var phi_1306_: bool;
    var phi_1322_: bool;
    var phi_1343_: bool;
    var phi_1359_: bool;
    var phi_1375_: bool;
    var phi_1391_: bool;
    var phi_944_: bool;
    var phi_961_: bool;
    var phi_978_: bool;
    var phi_1026_: bool;
    var phi_1042_: bool;
    var phi_1058_: bool;
    var phi_1074_: bool;
    var phi_1399_: type_20_;
    var phi_1569_: type_20_;
    var phi_1571_: type_20_;
    var phi_1620_: vec4<f32>;
    var phi_1633_: vec4<f32>;
    var phi_1646_: vec4<f32>;
    var phi_1659_: vec4<f32>;
    var phi_1595_: vec4<f32>;
    var phi_1608_: vec4<f32>;
    var phi_1660_: vec4<f32>;
    var phi_1661_: vec4<f32>;
    var phi_1662_: vec4<f32>;
    var phi_1663_: vec4<f32>;
    var phi_1664_: vec4<f32>;
    var phi_1665_: vec4<f32>;
    var phi_1666_: vec4<f32>;
    var phi_1667_: vec4<f32>;
    var phi_1669_: vec4<f32>;
    var phi_1670_: vec4<f32>;
    var phi_1671_: vec4<f32>;
    var phi_1672_: vec4<f32>;
    var phi_1673_: bool;
    var phi_7886_: bool;
    var phi_1682_: vec4<f32>;
    var phi_1685_: vec4<f32>;
    var phi_1687_: vec4<f32>;
    var phi_1689_: vec4<f32>;
    var phi_1691_: vec4<f32>;
    var phi_1693_: vec4<f32>;
    var phi_1695_: vec4<f32>;
    var phi_1697_: vec4<f32>;
    var phi_1699_: vec4<f32>;
    var phi_1701_: vec4<f32>;
    var phi_1703_: u32;
    var phi_1721_: f32;
    var phi_1838_: bool;
    var phi_1844_: f32;
    var phi_1845_: f32;
    var phi_1786_: f32;
    var phi_1787_: f32;
    var phi_1846_: f32;
    var phi_1857_: f32;
    var phi_1974_: bool;
    var phi_1980_: f32;
    var phi_1981_: f32;
    var phi_1922_: f32;
    var phi_1923_: f32;
    var phi_1982_: f32;
    var phi_1993_: f32;
    var phi_2111_: bool;
    var phi_2117_: f32;
    var phi_2118_: f32;
    var phi_2059_: f32;
    var phi_2060_: f32;
    var phi_2119_: f32;
    var phi_2130_: f32;
    var phi_2248_: bool;
    var phi_2254_: f32;
    var phi_2255_: f32;
    var phi_2196_: f32;
    var phi_2197_: f32;
    var phi_2256_: f32;
    var phi_2267_: f32;
    var phi_2384_: bool;
    var phi_2390_: f32;
    var phi_2391_: f32;
    var phi_2332_: f32;
    var phi_2333_: f32;
    var phi_2392_: f32;
    var phi_2406_: f32;
    var phi_2417_: bool;
    var phi_2423_: f32;
    var phi_2440_: f32;
    var phi_2451_: bool;
    var phi_2457_: f32;
    var phi_2458_: f32;
    var phi_2476_: bool;
    var phi_2478_: bool;
    var phi_2479_: bool;
    var phi_2497_: f32;
    var phi_2508_: f32;
    var phi_2626_: bool;
    var phi_2632_: f32;
    var phi_2633_: f32;
    var phi_2574_: f32;
    var phi_2575_: f32;
    var phi_2634_: f32;
    var phi_2752_: bool;
    var phi_2758_: f32;
    var phi_2759_: f32;
    var phi_2700_: f32;
    var phi_2701_: f32;
    var phi_2760_: f32;
    var phi_2919_: bool;
    var phi_2925_: f32;
    var phi_2926_: f32;
    var phi_2867_: f32;
    var phi_2868_: f32;
    var phi_2927_: f32;
    var phi_3055_: bool;
    var phi_3061_: f32;
    var phi_3062_: f32;
    var phi_3003_: f32;
    var phi_3004_: f32;
    var phi_3063_: f32;
    var phi_3093_: type_19_;
    var phi_3104_: f32;
    var phi_3115_: f32;
    var phi_3261_: type_19_;
    var phi_3262_: type_19_;
    var phi_3368_: type_19_;
    var phi_3370_: u32;
    var phi_3373_: type_19_;
    var phi_3473_: type_19_;
    var phi_3475_: type_19_;
    var phi_3476_: bool;
    var phi_3480_: type_19_;
    var phi_3533_: type_19_;
    var phi_3371_: u32;
    var phi_3374_: type_19_;
    var phi_7816_: bool;
    var phi_3597_: array<f32, 2>;
    var phi_3620_: array<f32, 2>;
    var phi_3630_: u32;
    var phi_3631_: u32;
    var phi_3674_: bool;
    var phi_3691_: bool;
    var phi_3712_: vec4<f32>;
    var phi_3723_: vec4<f32>;
    var phi_3752_: bool;
    var phi_3768_: vec4<f32>;
    var phi_3779_: bool;
    var phi_3795_: vec4<f32>;
    var phi_3806_: bool;
    var phi_3822_: vec4<f32>;
    var phi_3823_: vec4<f32>;
    var phi_3824_: vec4<f32>;
    var phi_3825_: vec4<f32>;
    var phi_3839_: f32;
    var phi_3850_: f32;
    var phi_3968_: bool;
    var phi_3974_: f32;
    var phi_3975_: f32;
    var phi_3916_: f32;
    var phi_3917_: f32;
    var phi_3976_: f32;
    var phi_4094_: bool;
    var phi_4100_: f32;
    var phi_4101_: f32;
    var phi_4042_: f32;
    var phi_4043_: f32;
    var phi_4102_: f32;
    var phi_4261_: bool;
    var phi_4267_: f32;
    var phi_4268_: f32;
    var phi_4209_: f32;
    var phi_4210_: f32;
    var phi_4269_: f32;
    var phi_4397_: bool;
    var phi_4403_: f32;
    var phi_4404_: f32;
    var phi_4345_: f32;
    var phi_4346_: f32;
    var phi_4405_: f32;
    var phi_4435_: type_19_;
    var phi_4446_: f32;
    var phi_4457_: f32;
    var phi_4603_: type_19_;
    var phi_4604_: type_19_;
    var phi_4710_: type_19_;
    var phi_4712_: u32;
    var phi_4715_: type_19_;
    var phi_4815_: type_19_;
    var phi_4817_: type_19_;
    var phi_4818_: bool;
    var phi_4822_: type_19_;
    var phi_4875_: type_19_;
    var phi_4713_: u32;
    var phi_4716_: type_19_;
    var phi_8157_: bool;
    var phi_4939_: array<f32, 2>;
    var phi_4962_: array<f32, 2>;
    var phi_4972_: u32;
    var phi_4973_: u32;
    var phi_5016_: bool;
    var phi_5033_: bool;
    var phi_5054_: vec4<f32>;
    var phi_5065_: vec4<f32>;
    var phi_5094_: bool;
    var phi_5110_: vec4<f32>;
    var phi_5121_: bool;
    var phi_5137_: vec4<f32>;
    var phi_5148_: bool;
    var phi_5164_: vec4<f32>;
    var phi_5165_: vec4<f32>;
    var phi_5166_: vec4<f32>;
    var phi_5167_: vec4<f32>;
    var phi_8283_: bool;
    var phi_5168_: vec4<f32>;
    var phi_5169_: vec4<f32>;
    var phi_5170_: vec4<f32>;
    var phi_5171_: vec4<f32>;
    var phi_5172_: vec4<f32>;
    var phi_8282_: bool;
    var phi_5173_: vec4<f32>;
    var phi_5174_: vec4<f32>;
    var phi_5175_: vec4<f32>;
    var phi_5176_: vec4<f32>;
    var phi_5177_: vec4<f32>;
    var phi_5178_: vec4<f32>;
    var phi_5179_: vec4<f32>;
    var phi_5180_: vec4<f32>;
    var phi_5181_: vec4<f32>;
    var phi_5182_: vec4<f32>;
    var phi_8281_: bool;
    var phi_5183_: vec4<f32>;
    var phi_5184_: vec4<f32>;
    var phi_5185_: vec4<f32>;
    var phi_5186_: vec4<f32>;
    var phi_5187_: vec4<f32>;
    var phi_5188_: vec4<f32>;
    var phi_5189_: vec4<f32>;
    var phi_5190_: vec4<f32>;
    var phi_5191_: vec4<f32>;
    var phi_5192_: vec4<f32>;
    var phi_5193_: bool;
    var phi_5586_: f32;
    var phi_5597_: f32;
    var phi_5609_: f32;
    var phi_5620_: f32;
    var phi_5633_: f32;
    var phi_5638_: f32;
    var phi_5643_: f32;
    var phi_5648_: f32;
    var phi_5673_: f32;
    var phi_5674_: f32;
    var phi_5675_: f32;
    var phi_5676_: f32;
    var phi_5677_: f32;
    var phi_5678_: f32;
    var phi_5679_: f32;
    var phi_5680_: f32;
    var phi_5709_: f32;
    var phi_5712_: f32;
    var phi_5714_: f32;
    var phi_5716_: f32;
    var phi_5718_: u32;
    var phi_5720_: f32;
    var phi_5722_: f32;
    var phi_5724_: f32;
    var phi_5726_: f32;
    var phi_5787_: f32;
    var phi_5788_: f32;
    var phi_5789_: f32;
    var phi_5790_: f32;
    var phi_5710_: f32;
    var phi_5713_: f32;
    var phi_5715_: f32;
    var phi_5717_: f32;
    var phi_5719_: u32;
    var phi_5721_: f32;
    var phi_5723_: f32;
    var phi_5725_: f32;
    var phi_5727_: f32;
    var phi_8267_: bool;
    var phi_5870_: array<f32, 2>;
    var phi_5871_: array<f32, 2>;
    var phi_5881_: u32;
    var phi_5899_: bool;
    var phi_5923_: bool;
    var phi_5948_: bool;
    var phi_5972_: bool;
    var phi_5979_: array<f32, 2>;
    var phi_5980_: array<f32, 2>;
    var phi_5992_: vec4<f32>;
    var phi_6004_: vec4<f32>;
    var phi_6016_: vec4<f32>;
    var phi_6028_: vec4<f32>;
    var phi_6057_: bool;
    var phi_6073_: vec4<f32>;
    var phi_6084_: bool;
    var phi_6100_: vec4<f32>;
    var phi_6111_: bool;
    var phi_6127_: vec4<f32>;
    var phi_6153_: bool;
    var phi_6169_: vec4<f32>;
    var phi_6180_: bool;
    var phi_6196_: vec4<f32>;
    var phi_6207_: bool;
    var phi_6223_: vec4<f32>;
    var phi_6224_: vec4<f32>;
    var phi_6225_: vec4<f32>;
    var phi_6226_: vec4<f32>;
    var phi_6227_: vec4<f32>;
    var phi_6228_: vec4<f32>;
    var phi_6229_: vec4<f32>;
    var phi_5226_: f32;
    var phi_5237_: f32;
    var phi_5250_: f32;
    var phi_5255_: f32;
    var phi_5272_: f32;
    var phi_5273_: f32;
    var phi_5274_: f32;
    var phi_5275_: f32;
    var phi_5290_: f32;
    var phi_5293_: f32;
    var phi_5295_: f32;
    var phi_5297_: f32;
    var phi_5299_: u32;
    var phi_5301_: f32;
    var phi_5303_: f32;
    var phi_5340_: f32;
    var phi_5341_: f32;
    var phi_5291_: f32;
    var phi_5294_: f32;
    var phi_5296_: f32;
    var phi_5298_: f32;
    var phi_5300_: u32;
    var phi_5302_: f32;
    var phi_5304_: f32;
    var phi_8307_: bool;
    var phi_5390_: array<f32, 2>;
    var phi_5400_: u32;
    var phi_5418_: bool;
    var phi_5442_: bool;
    var phi_5449_: array<f32, 2>;
    var phi_5461_: vec4<f32>;
    var phi_5473_: vec4<f32>;
    var phi_5502_: bool;
    var phi_5518_: vec4<f32>;
    var phi_5529_: bool;
    var phi_5545_: vec4<f32>;
    var phi_5556_: bool;
    var phi_5572_: vec4<f32>;
    var phi_5573_: vec4<f32>;
    var phi_5574_: vec4<f32>;
    var phi_5575_: vec4<f32>;
    var phi_8320_: bool;
    var phi_6230_: vec4<f32>;
    var phi_6231_: vec4<f32>;
    var phi_6232_: vec4<f32>;
    var phi_6233_: vec4<f32>;
    var phi_6234_: vec4<f32>;
    var phi_6235_: vec4<f32>;
    var phi_6236_: vec4<f32>;
    var phi_6237_: vec4<f32>;
    var phi_6238_: vec4<f32>;
    var phi_6239_: vec4<f32>;
    var phi_8319_: bool;
    var phi_6240_: vec4<f32>;
    var phi_6241_: vec4<f32>;
    var phi_6242_: vec4<f32>;
    var phi_6243_: vec4<f32>;
    var phi_6244_: vec4<f32>;
    var phi_6245_: vec4<f32>;
    var phi_6246_: vec4<f32>;
    var phi_6247_: vec4<f32>;
    var phi_6248_: vec4<f32>;
    var phi_6249_: vec4<f32>;
    var phi_8318_: bool;
    var phi_1683_: vec4<f32>;
    var phi_1686_: vec4<f32>;
    var phi_1688_: vec4<f32>;
    var phi_1690_: vec4<f32>;
    var phi_1692_: vec4<f32>;
    var phi_1694_: vec4<f32>;
    var phi_1696_: vec4<f32>;
    var phi_1698_: vec4<f32>;
    var phi_1700_: vec4<f32>;
    var phi_1702_: vec4<f32>;
    var phi_1704_: u32;
    var phi_8317_: bool;
    var local: vec4<f32>;
    var local_1_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_6381_: bool;
    var phi_6397_: bool;
    var phi_6413_: bool;
    var phi_6429_: bool;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var phi_6676_: bool;
    var phi_6692_: bool;
    var phi_6708_: bool;
    var phi_6724_: bool;
    var phi_6740_: bool;
    var phi_6756_: bool;
    var phi_6772_: bool;
    var phi_6788_: bool;
    var phi_6848_: bool;
    var phi_6864_: bool;
    var phi_6880_: bool;
    var phi_6896_: bool;
    var phi_6913_: bool;
    var phi_6929_: bool;
    var phi_6945_: bool;
    var phi_6961_: bool;
    var phi_7021_: bool;
    var phi_7037_: bool;
    var phi_7053_: bool;
    var phi_7069_: bool;
    var phi_7192_: bool;
    var phi_7198_: f32;
    var phi_7199_: f32;
    var phi_7140_: f32;
    var phi_7141_: f32;
    var phi_7200_: f32;
    var phi_7236_: bool;
    var phi_7252_: bool;
    var phi_7268_: bool;
    var phi_7284_: bool;
    var phi_7313_: bool;
    var phi_7329_: bool;
    var phi_7345_: bool;
    var phi_7361_: bool;
    var phi_7369_: type_20_;
    var phi_6449_: bool;
    var phi_6465_: bool;
    var phi_6481_: bool;
    var phi_6497_: bool;
    var phi_6557_: bool;
    var phi_6573_: bool;
    var phi_6589_: bool;
    var phi_6605_: bool;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var phi_8375_: bool;
    var phi_505_: vec4<f32>;
    var phi_508_: vec4<f32>;
    var phi_510_: vec4<f32>;
    var phi_512_: vec4<f32>;
    var phi_514_: u32;
    var phi_8374_: bool;
    var local_26_: vec4<f32>;
    var phi_7461_: bool;
    var local_27_: vec4<f32>;
    var phi_7478_: bool;
    var local_28_: vec4<f32>;
    var phi_7495_: bool;
    var local_29_: vec4<f32>;
    var phi_7512_: bool;
    var local_30_: vec4<f32>;
    var phi_7541_: bool;
    var local_31_: vec4<f32>;
    var phi_7558_: bool;
    var local_32_: vec4<f32>;
    var phi_7575_: bool;
    var local_33_: vec4<f32>;
    var phi_7592_: bool;
    var local_34_: vec4<f32>;
    var phi_7646_: bool;
    var local_35_: vec4<f32>;
    var phi_7663_: bool;
    var local_36_: vec4<f32>;
    var phi_7680_: bool;
    var local_37_: vec4<f32>;
    var phi_7697_: bool;
    var local_38_: vec4<f32>;
    var phi_7726_: bool;
    var local_39_: vec4<f32>;
    var phi_7743_: bool;
    var local_40_: vec4<f32>;
    var phi_7760_: bool;
    var local_41_: vec4<f32>;
    var phi_7777_: bool;
    var local_42_: vec4<f32>;
    var local_43_: vec4<f32>;
    var local_44_: vec4<f32>;
    var local_45_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e83_ = wg_id_1_;
            let _e84_ = local_id_1_;
            let _e86_ = arrayLength((&inputs.member));
            let _e88_ = arrayLength((&mod_inputs.member));
            let _e90_ = arrayLength((&stage_params.member));
            let _e92_ = arrayLength((&tile_checkpoints.member));
            let _e94_ = arrayLength((&outputs.member));
            let _e96_ = arrayLength((&aux_outputs.member));
            let _e98_ = (_e84_.x & 255u);
            let _e103_ = uniforms.member.member_2_;
            let _e106_ = uniforms.member.member_3_;
            let _e109_ = uniforms.member.member;
            let _e112_ = uniforms.member.member_1_;
            if (_e83_.y >= _e103_) {
            } else {
                if (_e83_.z >= _e106_) {
                } else {
                    if (_e112_ == 0u) {
                    } else {
                        if (_e109_ == 0u) {
                        } else {
                            let _e118_ = ((_e83_.z * _e103_) + _e83_.y);
                            let _e121_ = uniforms.member.member_7_;
                            let _e123_ = ((_e121_ & 1u) != 0u);
                            let _e127_ = ((_e121_ & 4u) != 0u);
                            let _e130_ = uniforms.member.member_6_;
                            let _e131_ = select(2u, 1u, _e123_);
                            let _e132_ = select(4u, 2u, _e123_);
                            let _e134_ = (_e118_ * 20u);
                            let _e135_ = (_e134_ < _e90_);
                            if _e135_ {
                                if _e135_ {
                                } else {
                                    break;
                                }
                                let _e138_ = stage_params.member[_e134_];
                                phi_187_ = _e138_;
                            } else {
                                phi_187_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e140_ = phi_187_;
                            let _e141_ = (_e134_ + 1u);
                            let _e142_ = (_e141_ < _e90_);
                            if _e142_ {
                                if _e142_ {
                                } else {
                                    break;
                                }
                                let _e145_ = stage_params.member[_e141_];
                                phi_200_ = _e145_;
                            } else {
                                phi_200_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e147_ = phi_200_;
                            let _e148_ = (_e134_ + 2u);
                            let _e149_ = (_e148_ < _e90_);
                            if _e149_ {
                                if _e149_ {
                                } else {
                                    break;
                                }
                                let _e152_ = stage_params.member[_e148_];
                                phi_213_ = _e152_;
                            } else {
                                phi_213_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e154_ = phi_213_;
                            let _e155_ = (_e134_ + 3u);
                            let _e156_ = (_e155_ < _e90_);
                            if _e156_ {
                                if _e156_ {
                                } else {
                                    break;
                                }
                                let _e159_ = stage_params.member[_e155_];
                                phi_226_ = _e159_;
                            } else {
                                phi_226_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e161_ = phi_226_;
                            let _e162_ = (_e134_ + 4u);
                            let _e163_ = (_e162_ < _e90_);
                            if _e163_ {
                                if _e163_ {
                                } else {
                                    break;
                                }
                                let _e166_ = stage_params.member[_e162_];
                                phi_239_ = _e166_;
                            } else {
                                phi_239_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e168_ = phi_239_;
                            let _e169_ = (_e134_ + 5u);
                            let _e170_ = (_e169_ < _e90_);
                            if _e170_ {
                                if _e170_ {
                                } else {
                                    break;
                                }
                                let _e173_ = stage_params.member[_e169_];
                                phi_252_ = _e173_;
                            } else {
                                phi_252_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e175_ = phi_252_;
                            let _e176_ = (_e134_ + 6u);
                            let _e177_ = (_e176_ < _e90_);
                            if _e177_ {
                                if _e177_ {
                                } else {
                                    break;
                                }
                                let _e180_ = stage_params.member[_e176_];
                                phi_265_ = _e180_;
                            } else {
                                phi_265_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e182_ = phi_265_;
                            let _e183_ = (_e134_ + 7u);
                            let _e184_ = (_e183_ < _e90_);
                            if _e184_ {
                                if _e184_ {
                                } else {
                                    break;
                                }
                                let _e187_ = stage_params.member[_e183_];
                                phi_278_ = _e187_;
                            } else {
                                phi_278_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e189_ = phi_278_;
                            let _e190_ = (_e134_ + 8u);
                            let _e191_ = (_e190_ < _e90_);
                            if _e191_ {
                                if _e191_ {
                                } else {
                                    break;
                                }
                                let _e194_ = stage_params.member[_e190_];
                                phi_291_ = _e194_;
                            } else {
                                phi_291_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e196_ = phi_291_;
                            let _e197_ = (_e134_ + 9u);
                            let _e198_ = (_e197_ < _e90_);
                            if _e198_ {
                                if _e198_ {
                                } else {
                                    break;
                                }
                                let _e201_ = stage_params.member[_e197_];
                                phi_304_ = _e201_;
                            } else {
                                phi_304_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e203_ = phi_304_;
                            let _e204_ = (_e134_ + 10u);
                            let _e205_ = (_e204_ < _e90_);
                            if _e205_ {
                                if _e205_ {
                                } else {
                                    break;
                                }
                                let _e208_ = stage_params.member[_e204_];
                                phi_317_ = _e208_;
                            } else {
                                phi_317_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e210_ = phi_317_;
                            let _e211_ = (_e134_ + 11u);
                            let _e212_ = (_e211_ < _e90_);
                            if _e212_ {
                                if _e212_ {
                                } else {
                                    break;
                                }
                                let _e215_ = stage_params.member[_e211_];
                                phi_330_ = _e215_;
                            } else {
                                phi_330_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e217_ = phi_330_;
                            let _e218_ = (_e134_ + 12u);
                            let _e219_ = (_e218_ < _e90_);
                            if _e219_ {
                                if _e219_ {
                                } else {
                                    break;
                                }
                                let _e222_ = stage_params.member[_e218_];
                                phi_343_ = _e222_;
                            } else {
                                phi_343_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e224_ = phi_343_;
                            let _e226_ = (_e134_ + 13u);
                            let _e227_ = (_e226_ < _e90_);
                            if _e227_ {
                                if _e227_ {
                                } else {
                                    break;
                                }
                                let _e230_ = stage_params.member[_e226_];
                                phi_357_ = _e230_;
                            } else {
                                phi_357_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e232_ = phi_357_;
                            let _e233_ = (_e134_ + 14u);
                            let _e234_ = (_e233_ < _e90_);
                            if _e234_ {
                                if _e234_ {
                                } else {
                                    break;
                                }
                                let _e237_ = stage_params.member[_e233_];
                                phi_370_ = _e237_;
                            } else {
                                phi_370_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e239_ = phi_370_;
                            let _e240_ = (_e134_ + 15u);
                            let _e241_ = (_e240_ < _e90_);
                            if _e241_ {
                                if _e241_ {
                                } else {
                                    break;
                                }
                                let _e244_ = stage_params.member[_e240_];
                                phi_383_ = _e244_;
                            } else {
                                phi_383_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e246_ = phi_383_;
                            let _e247_ = (_e134_ + 16u);
                            let _e248_ = (_e247_ < _e90_);
                            if _e248_ {
                                if _e248_ {
                                } else {
                                    break;
                                }
                                let _e251_ = stage_params.member[_e247_];
                                phi_396_ = _e251_;
                            } else {
                                phi_396_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e253_ = phi_396_;
                            let _e254_ = (_e134_ + 17u);
                            let _e255_ = (_e254_ < _e90_);
                            if _e255_ {
                                if _e255_ {
                                } else {
                                    break;
                                }
                                let _e258_ = stage_params.member[_e254_];
                                phi_409_ = _e258_;
                            } else {
                                phi_409_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e260_ = phi_409_;
                            let _e261_ = (_e134_ + 18u);
                            let _e262_ = (_e261_ < _e90_);
                            if _e262_ {
                                if _e262_ {
                                } else {
                                    break;
                                }
                                let _e265_ = stage_params.member[_e261_];
                                phi_422_ = _e265_;
                            } else {
                                phi_422_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e267_ = phi_422_;
                            let _e270_ = ((_e118_ * (_e112_ + 1u)) * 4u);
                            let _e273_ = uniforms.member.member_5_;
                            let _e275_ = select(_e273_, _e112_, (_e273_ == 0u));
                            let _e278_ = uniforms.member.member_4_;
                            let _e281_ = (_e278_ + (_e83_.x * _e275_));
                            if (_e281_ >= _e112_) {
                            } else {
                                let _e283_ = (_e281_ + _e275_);
                                let _e285_ = select(_e112_, _e283_, (_e283_ < _e112_));
                                let _e287_ = (_e270_ + (_e281_ * 4u));
                                let _e288_ = (_e287_ < _e92_);
                                if _e288_ {
                                    if _e288_ {
                                    } else {
                                        break;
                                    }
                                    let _e291_ = tile_checkpoints.member[_e287_];
                                    phi_463_ = _e291_;
                                } else {
                                    phi_463_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e293_ = phi_463_;
                                let _e294_ = (_e287_ + 1u);
                                let _e295_ = (_e294_ < _e92_);
                                if _e295_ {
                                    if _e295_ {
                                    } else {
                                        break;
                                    }
                                    let _e298_ = tile_checkpoints.member[_e294_];
                                    phi_476_ = _e298_;
                                } else {
                                    phi_476_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e300_ = phi_476_;
                                let _e301_ = (_e287_ + 2u);
                                let _e302_ = (_e301_ < _e92_);
                                if _e302_ {
                                    if _e302_ {
                                    } else {
                                        break;
                                    }
                                    let _e305_ = tile_checkpoints.member[_e301_];
                                    phi_489_ = _e305_;
                                } else {
                                    phi_489_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e307_ = phi_489_;
                                let _e308_ = (_e287_ + 3u);
                                let _e309_ = (_e308_ < _e92_);
                                if _e309_ {
                                    if _e309_ {
                                    } else {
                                        break;
                                    }
                                    let _e312_ = tile_checkpoints.member[_e308_];
                                    phi_502_ = _e312_;
                                } else {
                                    phi_502_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e314_ = phi_502_;
                                phi_7936_ = false;
                                phi_504_ = _e314_;
                                phi_507_ = _e307_;
                                phi_509_ = _e300_;
                                phi_511_ = _e293_;
                                phi_513_ = _e281_;
                                loop {
                                    let _e316_ = phi_7936_;
                                    let _e318_ = phi_504_;
                                    let _e320_ = phi_507_;
                                    let _e322_ = phi_509_;
                                    let _e324_ = phi_511_;
                                    let _e326_ = phi_513_;
                                    local_26_ = _e324_;
                                    local_27_ = _e324_;
                                    local_28_ = _e324_;
                                    local_29_ = _e324_;
                                    local_30_ = _e322_;
                                    local_31_ = _e322_;
                                    local_32_ = _e322_;
                                    local_33_ = _e322_;
                                    local_34_ = _e320_;
                                    local_35_ = _e320_;
                                    local_36_ = _e320_;
                                    local_37_ = _e320_;
                                    local_38_ = _e318_;
                                    local_39_ = _e318_;
                                    local_40_ = _e318_;
                                    local_41_ = _e318_;
                                    let _e327_ = (_e326_ < _e285_);
                                    if _e327_ {
                                        let _e328_ = (_e326_ * 256u);
                                        let _e329_ = (_e328_ + _e98_);
                                        let _e330_ = (_e329_ < _e109_);
                                        if (_e328_ >= _e109_) {
                                            phi_534_ = 0u;
                                        } else {
                                            let _e332_ = (_e109_ - _e328_);
                                            phi_534_ = select(_e332_, 256u, (_e332_ > 256u));
                                        }
                                        let _e336_ = phi_534_;
                                        if (_e326_ > _e281_) {
                                            if (_e98_ == 0u) {
                                                let _e340_ = (_e270_ + (_e326_ * 4u));
                                                let _e342_ = bitcast<u32>(_e324_.x);
                                                let _e343_ = (_e342_ & 2139095040u);
                                                if (_e343_ == 2139095040u) {
                                                    phi_556_ = true;
                                                } else {
                                                    phi_556_ = (_e343_ == 0u);
                                                }
                                                let _e347_ = phi_556_;
                                                let _e351_ = bitcast<u32>(_e324_.y);
                                                let _e352_ = (_e351_ & 2139095040u);
                                                if (_e352_ == 2139095040u) {
                                                    phi_573_ = true;
                                                } else {
                                                    phi_573_ = (_e352_ == 0u);
                                                }
                                                let _e356_ = phi_573_;
                                                let _e360_ = bitcast<u32>(_e324_.z);
                                                let _e361_ = (_e360_ & 2139095040u);
                                                if (_e361_ == 2139095040u) {
                                                    phi_590_ = true;
                                                } else {
                                                    phi_590_ = (_e361_ == 0u);
                                                }
                                                let _e365_ = phi_590_;
                                                let _e369_ = bitcast<u32>(_e324_.w);
                                                let _e370_ = (_e369_ & 2139095040u);
                                                if (_e370_ == 2139095040u) {
                                                    phi_607_ = true;
                                                } else {
                                                    phi_607_ = (_e370_ == 0u);
                                                }
                                                let _e374_ = phi_607_;
                                                let _e378_ = (_e340_ < _e92_);
                                                if _e378_ {
                                                    if _e378_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e340_] = vec4<f32>(bitcast<f32>(select(_e342_, 0u, _e347_)), bitcast<f32>(select(_e351_, 0u, _e356_)), bitcast<f32>(select(_e360_, 0u, _e365_)), bitcast<f32>(select(_e369_, 0u, _e374_)));
                                                }
                                                let _e381_ = (_e340_ + 1u);
                                                let _e383_ = bitcast<u32>(_e322_.x);
                                                let _e384_ = (_e383_ & 2139095040u);
                                                if (_e384_ == 2139095040u) {
                                                    phi_636_ = true;
                                                } else {
                                                    phi_636_ = (_e384_ == 0u);
                                                }
                                                let _e388_ = phi_636_;
                                                let _e392_ = bitcast<u32>(_e322_.y);
                                                let _e393_ = (_e392_ & 2139095040u);
                                                if (_e393_ == 2139095040u) {
                                                    phi_653_ = true;
                                                } else {
                                                    phi_653_ = (_e393_ == 0u);
                                                }
                                                let _e397_ = phi_653_;
                                                let _e401_ = bitcast<u32>(_e322_.z);
                                                let _e402_ = (_e401_ & 2139095040u);
                                                if (_e402_ == 2139095040u) {
                                                    phi_670_ = true;
                                                } else {
                                                    phi_670_ = (_e402_ == 0u);
                                                }
                                                let _e406_ = phi_670_;
                                                let _e410_ = bitcast<u32>(_e322_.w);
                                                let _e411_ = (_e410_ & 2139095040u);
                                                if (_e411_ == 2139095040u) {
                                                    phi_687_ = true;
                                                } else {
                                                    phi_687_ = (_e411_ == 0u);
                                                }
                                                let _e415_ = phi_687_;
                                                let _e419_ = (_e381_ < _e92_);
                                                if _e419_ {
                                                    if _e419_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e381_] = vec4<f32>(bitcast<f32>(select(_e383_, 0u, _e388_)), bitcast<f32>(select(_e392_, 0u, _e397_)), bitcast<f32>(select(_e401_, 0u, _e406_)), bitcast<f32>(select(_e410_, 0u, _e415_)));
                                                }
                                                if _e123_ {
                                                    let _e504_ = (_e340_ + 2u);
                                                    let _e505_ = (_e504_ < _e92_);
                                                    if _e505_ {
                                                        if _e505_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e504_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e508_ = (_e340_ + 3u);
                                                    let _e509_ = (_e508_ < _e92_);
                                                    if _e509_ {
                                                        if _e509_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e508_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                } else {
                                                    let _e422_ = (_e340_ + 2u);
                                                    let _e424_ = bitcast<u32>(_e320_.x);
                                                    let _e425_ = (_e424_ & 2139095040u);
                                                    if (_e425_ == 2139095040u) {
                                                        phi_741_ = true;
                                                    } else {
                                                        phi_741_ = (_e425_ == 0u);
                                                    }
                                                    let _e429_ = phi_741_;
                                                    let _e433_ = bitcast<u32>(_e320_.y);
                                                    let _e434_ = (_e433_ & 2139095040u);
                                                    if (_e434_ == 2139095040u) {
                                                        phi_758_ = true;
                                                    } else {
                                                        phi_758_ = (_e434_ == 0u);
                                                    }
                                                    let _e438_ = phi_758_;
                                                    let _e442_ = bitcast<u32>(_e320_.z);
                                                    let _e443_ = (_e442_ & 2139095040u);
                                                    if (_e443_ == 2139095040u) {
                                                        phi_775_ = true;
                                                    } else {
                                                        phi_775_ = (_e443_ == 0u);
                                                    }
                                                    let _e447_ = phi_775_;
                                                    let _e451_ = bitcast<u32>(_e320_.w);
                                                    let _e452_ = (_e451_ & 2139095040u);
                                                    if (_e452_ == 2139095040u) {
                                                        phi_792_ = true;
                                                    } else {
                                                        phi_792_ = (_e452_ == 0u);
                                                    }
                                                    let _e456_ = phi_792_;
                                                    let _e460_ = (_e422_ < _e92_);
                                                    if _e460_ {
                                                        if _e460_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e422_] = vec4<f32>(bitcast<f32>(select(_e424_, 0u, _e429_)), bitcast<f32>(select(_e433_, 0u, _e438_)), bitcast<f32>(select(_e442_, 0u, _e447_)), bitcast<f32>(select(_e451_, 0u, _e456_)));
                                                    }
                                                    let _e463_ = (_e340_ + 3u);
                                                    let _e465_ = bitcast<u32>(_e318_.x);
                                                    let _e466_ = (_e465_ & 2139095040u);
                                                    if (_e466_ == 2139095040u) {
                                                        phi_821_ = true;
                                                    } else {
                                                        phi_821_ = (_e466_ == 0u);
                                                    }
                                                    let _e470_ = phi_821_;
                                                    let _e474_ = bitcast<u32>(_e318_.y);
                                                    let _e475_ = (_e474_ & 2139095040u);
                                                    if (_e475_ == 2139095040u) {
                                                        phi_838_ = true;
                                                    } else {
                                                        phi_838_ = (_e475_ == 0u);
                                                    }
                                                    let _e479_ = phi_838_;
                                                    let _e483_ = bitcast<u32>(_e318_.z);
                                                    let _e484_ = (_e483_ & 2139095040u);
                                                    if (_e484_ == 2139095040u) {
                                                        phi_855_ = true;
                                                    } else {
                                                        phi_855_ = (_e484_ == 0u);
                                                    }
                                                    let _e488_ = phi_855_;
                                                    let _e492_ = bitcast<u32>(_e318_.w);
                                                    let _e493_ = (_e492_ & 2139095040u);
                                                    if (_e493_ == 2139095040u) {
                                                        phi_872_ = true;
                                                    } else {
                                                        phi_872_ = (_e493_ == 0u);
                                                    }
                                                    let _e497_ = phi_872_;
                                                    let _e501_ = (_e463_ < _e92_);
                                                    if _e501_ {
                                                        if _e501_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e463_] = vec4<f32>(bitcast<f32>(select(_e465_, 0u, _e470_)), bitcast<f32>(select(_e474_, 0u, _e479_)), bitcast<f32>(select(_e483_, 0u, _e488_)), bitcast<f32>(select(_e492_, 0u, _e497_)));
                                                    }
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e513_ = ((_e118_ * _e109_) + _e329_);
                                        if _e330_ {
                                            if (_e130_ == 0u) {
                                                let _e608_ = (((_e83_.z * _e109_) + _e329_) * _e131_);
                                                let _e609_ = (_e608_ < _e86_);
                                                if _e609_ {
                                                    if _e609_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    let _e612_ = inputs.member[_e608_];
                                                    phi_912_ = _e612_;
                                                } else {
                                                    phi_912_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e614_ = phi_912_;
                                                if _e123_ {
                                                    phi_929_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                } else {
                                                    let _e615_ = (_e608_ + 1u);
                                                    let _e616_ = (_e615_ < _e86_);
                                                    if _e616_ {
                                                        if _e616_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e619_ = inputs.member[_e615_];
                                                        phi_928_ = _e619_;
                                                    } else {
                                                        phi_928_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e621_ = phi_928_;
                                                    phi_929_ = _e621_;
                                                }
                                                let _e623_ = phi_929_;
                                                if _e123_ {
                                                    let _e830_ = bitcast<u32>(_e614_.x);
                                                    let _e831_ = (_e830_ & 2139095040u);
                                                    if (_e831_ == 2139095040u) {
                                                        phi_944_ = true;
                                                    } else {
                                                        phi_944_ = (_e831_ == 0u);
                                                    }
                                                    let _e835_ = phi_944_;
                                                    let _e837_ = bitcast<f32>(select(_e830_, 0u, _e835_));
                                                    let _e839_ = bitcast<u32>(_e614_.y);
                                                    let _e840_ = (_e839_ & 2139095040u);
                                                    if (_e840_ == 2139095040u) {
                                                        phi_961_ = true;
                                                    } else {
                                                        phi_961_ = (_e840_ == 0u);
                                                    }
                                                    let _e844_ = phi_961_;
                                                    let _e846_ = bitcast<f32>(select(_e839_, 0u, _e844_));
                                                    let _e848_ = bitcast<u32>(_e614_.z);
                                                    let _e849_ = (_e848_ & 2139095040u);
                                                    if (_e849_ == 2139095040u) {
                                                        phi_978_ = true;
                                                    } else {
                                                        phi_978_ = (_e849_ == 0u);
                                                    }
                                                    let _e853_ = phi_978_;
                                                    let _e855_ = bitcast<f32>(select(_e848_, 0u, _e853_));
                                                    let _e888_ = bitcast<u32>((((_e232_.x * _e837_) + (_e246_.x * _e846_)) + (_e260_.x * _e855_)));
                                                    let _e889_ = (_e888_ & 2139095040u);
                                                    if (_e889_ == 2139095040u) {
                                                        phi_1026_ = true;
                                                    } else {
                                                        phi_1026_ = (_e889_ == 0u);
                                                    }
                                                    let _e893_ = phi_1026_;
                                                    let _e896_ = bitcast<u32>((((_e232_.y * _e837_) + (_e246_.y * _e846_)) + (_e260_.y * _e855_)));
                                                    let _e897_ = (_e896_ & 2139095040u);
                                                    if (_e897_ == 2139095040u) {
                                                        phi_1042_ = true;
                                                    } else {
                                                        phi_1042_ = (_e897_ == 0u);
                                                    }
                                                    let _e901_ = phi_1042_;
                                                    let _e904_ = bitcast<u32>((((_e232_.z * _e837_) + (_e246_.z * _e846_)) + (_e260_.z * _e855_)));
                                                    let _e905_ = (_e904_ & 2139095040u);
                                                    if (_e905_ == 2139095040u) {
                                                        phi_1058_ = true;
                                                    } else {
                                                        phi_1058_ = (_e905_ == 0u);
                                                    }
                                                    let _e909_ = phi_1058_;
                                                    let _e912_ = bitcast<u32>((((_e232_.w * _e837_) + (_e246_.w * _e846_)) + (_e260_.w * _e855_)));
                                                    let _e913_ = (_e912_ & 2139095040u);
                                                    if (_e913_ == 2139095040u) {
                                                        phi_1074_ = true;
                                                    } else {
                                                        phi_1074_ = (_e913_ == 0u);
                                                    }
                                                    let _e917_ = phi_1074_;
                                                    let _e920_ = vec4<f32>(bitcast<f32>(select(_e888_, 0u, _e893_)), bitcast<f32>(select(_e896_, 0u, _e901_)), bitcast<f32>(select(_e904_, 0u, _e909_)), bitcast<f32>(select(_e912_, 0u, _e917_)));
                                                    phi_1399_ = type_20_(_e920_, _e920_);
                                                } else {
                                                    let _e625_ = bitcast<u32>(_e614_.x);
                                                    let _e626_ = (_e625_ & 2139095040u);
                                                    if (_e626_ == 2139095040u) {
                                                        phi_1093_ = true;
                                                    } else {
                                                        phi_1093_ = (_e626_ == 0u);
                                                    }
                                                    let _e630_ = phi_1093_;
                                                    let _e632_ = bitcast<f32>(select(_e625_, 0u, _e630_));
                                                    let _e634_ = bitcast<u32>(_e614_.y);
                                                    let _e635_ = (_e634_ & 2139095040u);
                                                    if (_e635_ == 2139095040u) {
                                                        phi_1110_ = true;
                                                    } else {
                                                        phi_1110_ = (_e635_ == 0u);
                                                    }
                                                    let _e639_ = phi_1110_;
                                                    let _e641_ = bitcast<f32>(select(_e634_, 0u, _e639_));
                                                    let _e643_ = bitcast<u32>(_e614_.z);
                                                    let _e644_ = (_e643_ & 2139095040u);
                                                    if (_e644_ == 2139095040u) {
                                                        phi_1127_ = true;
                                                    } else {
                                                        phi_1127_ = (_e644_ == 0u);
                                                    }
                                                    let _e648_ = phi_1127_;
                                                    let _e650_ = bitcast<f32>(select(_e643_, 0u, _e648_));
                                                    let _e652_ = bitcast<u32>(_e614_.w);
                                                    let _e653_ = (_e652_ & 2139095040u);
                                                    if (_e653_ == 2139095040u) {
                                                        phi_1144_ = true;
                                                    } else {
                                                        phi_1144_ = (_e653_ == 0u);
                                                    }
                                                    let _e657_ = phi_1144_;
                                                    let _e659_ = bitcast<f32>(select(_e652_, 0u, _e657_));
                                                    let _e661_ = bitcast<u32>(_e623_.x);
                                                    let _e662_ = (_e661_ & 2139095040u);
                                                    if (_e662_ == 2139095040u) {
                                                        phi_1161_ = true;
                                                    } else {
                                                        phi_1161_ = (_e662_ == 0u);
                                                    }
                                                    let _e666_ = phi_1161_;
                                                    let _e668_ = bitcast<f32>(select(_e661_, 0u, _e666_));
                                                    let _e670_ = bitcast<u32>(_e623_.y);
                                                    let _e671_ = (_e670_ & 2139095040u);
                                                    if (_e671_ == 2139095040u) {
                                                        phi_1178_ = true;
                                                    } else {
                                                        phi_1178_ = (_e671_ == 0u);
                                                    }
                                                    let _e675_ = phi_1178_;
                                                    let _e677_ = bitcast<f32>(select(_e670_, 0u, _e675_));
                                                    let _e679_ = (0.5f * (_e632_ + _e641_));
                                                    let _e681_ = (0.5f * (_e632_ - _e641_));
                                                    let _e683_ = (0.5f * (_e650_ + _e659_));
                                                    let _e685_ = (0.5f * (_e650_ - _e659_));
                                                    let _e687_ = (0.5f * (_e668_ + _e677_));
                                                    let _e689_ = (0.5f * (_e668_ - _e677_));
                                                    let _e718_ = (((_e232_.x * _e679_) + (_e246_.x * _e683_)) + (_e260_.x * _e687_));
                                                    let _e719_ = (((_e232_.y * _e679_) + (_e246_.y * _e683_)) + (_e260_.y * _e687_));
                                                    let _e720_ = (((_e232_.z * _e679_) + (_e246_.z * _e683_)) + (_e260_.z * _e687_));
                                                    let _e721_ = (((_e232_.w * _e679_) + (_e246_.w * _e683_)) + (_e260_.w * _e687_));
                                                    let _e750_ = (((_e239_.x * _e681_) + (_e253_.x * _e685_)) + (_e267_.x * _e689_));
                                                    let _e751_ = (((_e239_.y * _e681_) + (_e253_.y * _e685_)) + (_e267_.y * _e689_));
                                                    let _e752_ = (((_e239_.z * _e681_) + (_e253_.z * _e685_)) + (_e267_.z * _e689_));
                                                    let _e753_ = (((_e239_.w * _e681_) + (_e253_.w * _e685_)) + (_e267_.w * _e689_));
                                                    let _e758_ = bitcast<u32>((_e718_ + _e750_));
                                                    let _e759_ = (_e758_ & 2139095040u);
                                                    if (_e759_ == 2139095040u) {
                                                        phi_1274_ = true;
                                                    } else {
                                                        phi_1274_ = (_e759_ == 0u);
                                                    }
                                                    let _e763_ = phi_1274_;
                                                    let _e766_ = bitcast<u32>((_e719_ + _e751_));
                                                    let _e767_ = (_e766_ & 2139095040u);
                                                    if (_e767_ == 2139095040u) {
                                                        phi_1290_ = true;
                                                    } else {
                                                        phi_1290_ = (_e767_ == 0u);
                                                    }
                                                    let _e771_ = phi_1290_;
                                                    let _e774_ = bitcast<u32>((_e720_ + _e752_));
                                                    let _e775_ = (_e774_ & 2139095040u);
                                                    if (_e775_ == 2139095040u) {
                                                        phi_1306_ = true;
                                                    } else {
                                                        phi_1306_ = (_e775_ == 0u);
                                                    }
                                                    let _e779_ = phi_1306_;
                                                    let _e782_ = bitcast<u32>((_e721_ + _e753_));
                                                    let _e783_ = (_e782_ & 2139095040u);
                                                    if (_e783_ == 2139095040u) {
                                                        phi_1322_ = true;
                                                    } else {
                                                        phi_1322_ = (_e783_ == 0u);
                                                    }
                                                    let _e787_ = phi_1322_;
                                                    let _e795_ = bitcast<u32>((_e718_ - _e750_));
                                                    let _e796_ = (_e795_ & 2139095040u);
                                                    if (_e796_ == 2139095040u) {
                                                        phi_1343_ = true;
                                                    } else {
                                                        phi_1343_ = (_e796_ == 0u);
                                                    }
                                                    let _e800_ = phi_1343_;
                                                    let _e803_ = bitcast<u32>((_e719_ - _e751_));
                                                    let _e804_ = (_e803_ & 2139095040u);
                                                    if (_e804_ == 2139095040u) {
                                                        phi_1359_ = true;
                                                    } else {
                                                        phi_1359_ = (_e804_ == 0u);
                                                    }
                                                    let _e808_ = phi_1359_;
                                                    let _e811_ = bitcast<u32>((_e720_ - _e752_));
                                                    let _e812_ = (_e811_ & 2139095040u);
                                                    if (_e812_ == 2139095040u) {
                                                        phi_1375_ = true;
                                                    } else {
                                                        phi_1375_ = (_e812_ == 0u);
                                                    }
                                                    let _e816_ = phi_1375_;
                                                    let _e819_ = bitcast<u32>((_e721_ - _e753_));
                                                    let _e820_ = (_e819_ & 2139095040u);
                                                    if (_e820_ == 2139095040u) {
                                                        phi_1391_ = true;
                                                    } else {
                                                        phi_1391_ = (_e820_ == 0u);
                                                    }
                                                    let _e824_ = phi_1391_;
                                                    phi_1399_ = type_20_(vec4<f32>(bitcast<f32>(select(_e758_, 0u, _e763_)), bitcast<f32>(select(_e766_, 0u, _e771_)), bitcast<f32>(select(_e774_, 0u, _e779_)), bitcast<f32>(select(_e782_, 0u, _e787_))), vec4<f32>(bitcast<f32>(select(_e795_, 0u, _e800_)), bitcast<f32>(select(_e803_, 0u, _e808_)), bitcast<f32>(select(_e811_, 0u, _e816_)), bitcast<f32>(select(_e819_, 0u, _e824_))));
                                                }
                                                let _e923_ = phi_1399_;
                                                phi_1569_ = _e923_;
                                            } else {
                                                let _e515_ = (_e513_ * _e131_);
                                                let _e516_ = (_e515_ < _e86_);
                                                if _e516_ {
                                                    if _e516_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    let _e519_ = inputs.member[_e515_];
                                                    phi_1412_ = _e519_;
                                                } else {
                                                    phi_1412_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e521_ = phi_1412_;
                                                let _e523_ = bitcast<u32>(_e521_.x);
                                                let _e524_ = (_e523_ & 2139095040u);
                                                if (_e524_ == 2139095040u) {
                                                    phi_1424_ = true;
                                                } else {
                                                    phi_1424_ = (_e524_ == 0u);
                                                }
                                                let _e528_ = phi_1424_;
                                                let _e532_ = bitcast<u32>(_e521_.y);
                                                let _e533_ = (_e532_ & 2139095040u);
                                                if (_e533_ == 2139095040u) {
                                                    phi_1441_ = true;
                                                } else {
                                                    phi_1441_ = (_e533_ == 0u);
                                                }
                                                let _e537_ = phi_1441_;
                                                let _e541_ = bitcast<u32>(_e521_.z);
                                                let _e542_ = (_e541_ & 2139095040u);
                                                if (_e542_ == 2139095040u) {
                                                    phi_1458_ = true;
                                                } else {
                                                    phi_1458_ = (_e542_ == 0u);
                                                }
                                                let _e546_ = phi_1458_;
                                                let _e550_ = bitcast<u32>(_e521_.w);
                                                let _e551_ = (_e550_ & 2139095040u);
                                                if (_e551_ == 2139095040u) {
                                                    phi_1475_ = true;
                                                } else {
                                                    phi_1475_ = (_e551_ == 0u);
                                                }
                                                let _e555_ = phi_1475_;
                                                if _e123_ {
                                                    phi_1567_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                } else {
                                                    let _e559_ = (_e515_ + 1u);
                                                    let _e560_ = (_e559_ < _e86_);
                                                    if _e560_ {
                                                        if _e560_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e563_ = inputs.member[_e559_];
                                                        phi_1497_ = _e563_;
                                                    } else {
                                                        phi_1497_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e565_ = phi_1497_;
                                                    let _e567_ = bitcast<u32>(_e565_.x);
                                                    let _e568_ = (_e567_ & 2139095040u);
                                                    if (_e568_ == 2139095040u) {
                                                        phi_1509_ = true;
                                                    } else {
                                                        phi_1509_ = (_e568_ == 0u);
                                                    }
                                                    let _e572_ = phi_1509_;
                                                    let _e576_ = bitcast<u32>(_e565_.y);
                                                    let _e577_ = (_e576_ & 2139095040u);
                                                    if (_e577_ == 2139095040u) {
                                                        phi_1526_ = true;
                                                    } else {
                                                        phi_1526_ = (_e577_ == 0u);
                                                    }
                                                    let _e581_ = phi_1526_;
                                                    let _e585_ = bitcast<u32>(_e565_.z);
                                                    let _e586_ = (_e585_ & 2139095040u);
                                                    if (_e586_ == 2139095040u) {
                                                        phi_1543_ = true;
                                                    } else {
                                                        phi_1543_ = (_e586_ == 0u);
                                                    }
                                                    let _e590_ = phi_1543_;
                                                    let _e594_ = bitcast<u32>(_e565_.w);
                                                    let _e595_ = (_e594_ & 2139095040u);
                                                    if (_e595_ == 2139095040u) {
                                                        phi_1560_ = true;
                                                    } else {
                                                        phi_1560_ = (_e595_ == 0u);
                                                    }
                                                    let _e599_ = phi_1560_;
                                                    phi_1567_ = vec4<f32>(bitcast<f32>(select(_e567_, 0u, _e572_)), bitcast<f32>(select(_e576_, 0u, _e581_)), bitcast<f32>(select(_e585_, 0u, _e590_)), bitcast<f32>(select(_e594_, 0u, _e599_)));
                                                }
                                                let _e604_ = phi_1567_;
                                                phi_1569_ = type_20_(vec4<f32>(bitcast<f32>(select(_e523_, 0u, _e528_)), bitcast<f32>(select(_e532_, 0u, _e537_)), bitcast<f32>(select(_e541_, 0u, _e546_)), bitcast<f32>(select(_e550_, 0u, _e555_))), _e604_);
                                            }
                                            let _e925_ = phi_1569_;
                                            phi_1571_ = _e925_;
                                        } else {
                                            phi_1571_ = type_20_(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        }
                                        let _e927_ = phi_1571_;
                                        if _e330_ {
                                            if _e127_ {
                                                let _e930_ = (_e513_ * _e132_);
                                                if _e123_ {
                                                    let _e958_ = (_e930_ < _e88_);
                                                    if _e958_ {
                                                        if _e958_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e961_ = mod_inputs.member[_e930_];
                                                        phi_1595_ = _e961_;
                                                    } else {
                                                        phi_1595_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e963_ = phi_1595_;
                                                    let _e964_ = (_e930_ + 1u);
                                                    let _e965_ = (_e964_ < _e88_);
                                                    if _e965_ {
                                                        if _e965_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e968_ = mod_inputs.member[_e964_];
                                                        phi_1608_ = _e968_;
                                                    } else {
                                                        phi_1608_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e970_ = phi_1608_;
                                                    phi_1660_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    phi_1661_ = _e970_;
                                                    phi_1662_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    phi_1663_ = _e963_;
                                                } else {
                                                    let _e931_ = (_e930_ < _e88_);
                                                    if _e931_ {
                                                        if _e931_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e934_ = mod_inputs.member[_e930_];
                                                        phi_1620_ = _e934_;
                                                    } else {
                                                        phi_1620_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e936_ = phi_1620_;
                                                    let _e937_ = (_e930_ + 1u);
                                                    let _e938_ = (_e937_ < _e88_);
                                                    if _e938_ {
                                                        if _e938_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e941_ = mod_inputs.member[_e937_];
                                                        phi_1633_ = _e941_;
                                                    } else {
                                                        phi_1633_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e943_ = phi_1633_;
                                                    let _e944_ = (_e930_ + 2u);
                                                    let _e945_ = (_e944_ < _e88_);
                                                    if _e945_ {
                                                        if _e945_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e948_ = mod_inputs.member[_e944_];
                                                        phi_1646_ = _e948_;
                                                    } else {
                                                        phi_1646_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e950_ = phi_1646_;
                                                    let _e951_ = (_e930_ + 3u);
                                                    let _e952_ = (_e951_ < _e88_);
                                                    if _e952_ {
                                                        if _e952_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e955_ = mod_inputs.member[_e951_];
                                                        phi_1659_ = _e955_;
                                                    } else {
                                                        phi_1659_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e957_ = phi_1659_;
                                                    phi_1660_ = _e957_;
                                                    phi_1661_ = _e950_;
                                                    phi_1662_ = _e943_;
                                                    phi_1663_ = _e936_;
                                                }
                                                let _e972_ = phi_1660_;
                                                let _e974_ = phi_1661_;
                                                let _e976_ = phi_1662_;
                                                let _e978_ = phi_1663_;
                                                phi_1664_ = _e972_;
                                                phi_1665_ = _e974_;
                                                phi_1666_ = _e976_;
                                                phi_1667_ = _e978_;
                                            } else {
                                                phi_1664_ = vec4<f32>();
                                                phi_1665_ = vec4<f32>();
                                                phi_1666_ = vec4<f32>();
                                                phi_1667_ = vec4<f32>();
                                            }
                                            let _e980_ = phi_1664_;
                                            let _e982_ = phi_1665_;
                                            let _e984_ = phi_1666_;
                                            let _e986_ = phi_1667_;
                                            phi_1669_ = _e980_;
                                            phi_1670_ = _e982_;
                                            phi_1671_ = _e984_;
                                            phi_1672_ = _e986_;
                                            phi_1673_ = select(true, false, _e127_);
                                        } else {
                                            phi_1669_ = vec4<f32>();
                                            phi_1670_ = vec4<f32>();
                                            phi_1671_ = vec4<f32>();
                                            phi_1672_ = vec4<f32>();
                                            phi_1673_ = true;
                                        }
                                        let _e989_ = phi_1669_;
                                        let _e991_ = phi_1670_;
                                        let _e993_ = phi_1671_;
                                        let _e995_ = phi_1672_;
                                        let _e997_ = phi_1673_;
                                        let _e998_ = vec4(_e997_);
                                        let _e999_ = select(_e989_, vec4<f32>(0f, 0f, 0f, 0f), _e998_);
                                        let _e1000_ = select(_e991_, vec4<f32>(0f, 0f, 0f, 0f), _e998_);
                                        let _e1001_ = select(_e993_, vec4<f32>(0f, 0f, 0f, 0f), _e998_);
                                        let _e1002_ = select(_e995_, vec4<f32>(0f, 0f, 0f, 0f), _e998_);
                                        phi_7886_ = _e316_;
                                        phi_1682_ = _e318_;
                                        phi_1685_ = _e320_;
                                        phi_1687_ = _e322_;
                                        phi_1689_ = _e324_;
                                        phi_1691_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1693_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1695_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1697_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1699_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1701_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1703_ = 0u;
                                        loop {
                                            let _e1004_ = phi_7886_;
                                            let _e1006_ = phi_1682_;
                                            let _e1008_ = phi_1685_;
                                            let _e1010_ = phi_1687_;
                                            let _e1012_ = phi_1689_;
                                            let _e1014_ = phi_1691_;
                                            let _e1016_ = phi_1693_;
                                            let _e1018_ = phi_1695_;
                                            let _e1020_ = phi_1697_;
                                            let _e1022_ = phi_1699_;
                                            let _e1024_ = phi_1701_;
                                            let _e1026_ = phi_1703_;
                                            local = _e1024_;
                                            local_1_ = _e1024_;
                                            local_2_ = _e1024_;
                                            local_3_ = _e1024_;
                                            local_4_ = _e1022_;
                                            local_5_ = _e1022_;
                                            local_6_ = _e1022_;
                                            local_7_ = _e1022_;
                                            local_8_ = _e1018_;
                                            local_9_ = _e1018_;
                                            local_10_ = _e1018_;
                                            local_11_ = _e1018_;
                                            local_12_ = _e1016_;
                                            local_13_ = _e1016_;
                                            local_14_ = _e1016_;
                                            local_15_ = _e1016_;
                                            local_16_ = _e1024_;
                                            local_17_ = _e1022_;
                                            local_18_ = _e1018_;
                                            local_19_ = _e1016_;
                                            local_20_ = _e1024_;
                                            local_21_ = _e1022_;
                                            local_22_ = _e1020_;
                                            local_23_ = _e1018_;
                                            local_24_ = _e1016_;
                                            local_25_ = _e1014_;
                                            local_42_ = _e1006_;
                                            local_43_ = _e1008_;
                                            local_44_ = _e1010_;
                                            local_45_ = _e1012_;
                                            let _e1027_ = (_e1026_ < 4u);
                                            if _e1027_ {
                                                let _e1028_ = (_e1026_ & 3u);
                                                switch bitcast<i32>(_e1028_) {
                                                    case 0: {
                                                        phi_1721_ = _e140_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1721_ = _e140_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1721_ = _e140_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1721_ = _e140_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1035_ = phi_1721_;
                                                let _e1036_ = bitcast<u32>(_e1035_);
                                                let _e1037_ = (_e1036_ & 2139095040u);
                                                let _e1038_ = (_e1037_ == 2139095040u);
                                                if _e1038_ {
                                                    if ((_e1036_ & 2147483647u) > 2139095040u) {
                                                        phi_1787_ = 0.00001f;
                                                    } else {
                                                        if ((_e1036_ & 2147483648u) == 0u) {
                                                            phi_1786_ = 64f;
                                                        } else {
                                                            phi_1786_ = 0.00001f;
                                                        }
                                                        let _e1055_ = phi_1786_;
                                                        phi_1787_ = _e1055_;
                                                    }
                                                    let _e1057_ = phi_1787_;
                                                    phi_1846_ = _e1057_;
                                                } else {
                                                    if (_e1035_ < 0.00001f) {
                                                        phi_1845_ = 0.00001f;
                                                    } else {
                                                        if (_e1035_ > 64f) {
                                                            phi_1844_ = 64f;
                                                        } else {
                                                            if _e1038_ {
                                                                phi_1838_ = true;
                                                            } else {
                                                                phi_1838_ = (_e1037_ == 0u);
                                                            }
                                                            let _e1043_ = phi_1838_;
                                                            phi_1844_ = bitcast<f32>(select(_e1036_, 0u, _e1043_));
                                                        }
                                                        let _e1047_ = phi_1844_;
                                                        phi_1845_ = _e1047_;
                                                    }
                                                    let _e1049_ = phi_1845_;
                                                    phi_1846_ = _e1049_;
                                                }
                                                let _e1059_ = phi_1846_;
                                                switch bitcast<i32>(_e1028_) {
                                                    case 0: {
                                                        phi_1857_ = _e147_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1857_ = _e147_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1857_ = _e147_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1857_ = _e147_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1066_ = phi_1857_;
                                                let _e1067_ = bitcast<u32>(_e1066_);
                                                let _e1068_ = (_e1067_ & 2139095040u);
                                                let _e1069_ = (_e1068_ == 2139095040u);
                                                if _e1069_ {
                                                    if ((_e1067_ & 2147483647u) > 2139095040u) {
                                                        phi_1923_ = 0f;
                                                    } else {
                                                        if ((_e1067_ & 2147483648u) == 0u) {
                                                            phi_1922_ = 8f;
                                                        } else {
                                                            phi_1922_ = 0f;
                                                        }
                                                        let _e1086_ = phi_1922_;
                                                        phi_1923_ = _e1086_;
                                                    }
                                                    let _e1088_ = phi_1923_;
                                                    phi_1982_ = _e1088_;
                                                } else {
                                                    if (_e1066_ < 0f) {
                                                        phi_1981_ = 0f;
                                                    } else {
                                                        if (_e1066_ > 8f) {
                                                            phi_1980_ = 8f;
                                                        } else {
                                                            if _e1069_ {
                                                                phi_1974_ = true;
                                                            } else {
                                                                phi_1974_ = (_e1068_ == 0u);
                                                            }
                                                            let _e1074_ = phi_1974_;
                                                            phi_1980_ = bitcast<f32>(select(_e1067_, 0u, _e1074_));
                                                        }
                                                        let _e1078_ = phi_1980_;
                                                        phi_1981_ = _e1078_;
                                                    }
                                                    let _e1080_ = phi_1981_;
                                                    phi_1982_ = _e1080_;
                                                }
                                                let _e1090_ = phi_1982_;
                                                switch bitcast<i32>(_e1028_) {
                                                    case 0: {
                                                        phi_1993_ = _e154_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1993_ = _e154_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1993_ = _e154_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1993_ = _e154_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1097_ = phi_1993_;
                                                let _e1098_ = bitcast<u32>(_e1097_);
                                                let _e1099_ = (_e1098_ & 2139095040u);
                                                let _e1100_ = (_e1099_ == 2139095040u);
                                                if _e1100_ {
                                                    if ((_e1098_ & 2147483647u) > 2139095040u) {
                                                        phi_2060_ = 0f;
                                                    } else {
                                                        if ((_e1098_ & 2147483648u) == 0u) {
                                                            phi_2059_ = 5f;
                                                        } else {
                                                            phi_2059_ = -5f;
                                                        }
                                                        let _e1117_ = phi_2059_;
                                                        phi_2060_ = _e1117_;
                                                    }
                                                    let _e1119_ = phi_2060_;
                                                    phi_2119_ = _e1119_;
                                                } else {
                                                    if (_e1097_ < -5f) {
                                                        phi_2118_ = -5f;
                                                    } else {
                                                        if (_e1097_ > 5f) {
                                                            phi_2117_ = 5f;
                                                        } else {
                                                            if _e1100_ {
                                                                phi_2111_ = true;
                                                            } else {
                                                                phi_2111_ = (_e1099_ == 0u);
                                                            }
                                                            let _e1105_ = phi_2111_;
                                                            phi_2117_ = bitcast<f32>(select(_e1098_, 0u, _e1105_));
                                                        }
                                                        let _e1109_ = phi_2117_;
                                                        phi_2118_ = _e1109_;
                                                    }
                                                    let _e1111_ = phi_2118_;
                                                    phi_2119_ = _e1111_;
                                                }
                                                let _e1121_ = phi_2119_;
                                                switch bitcast<i32>(_e1028_) {
                                                    case 0: {
                                                        phi_2130_ = _e161_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2130_ = _e161_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2130_ = _e161_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2130_ = _e161_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1128_ = phi_2130_;
                                                let _e1129_ = bitcast<u32>(_e1128_);
                                                let _e1130_ = (_e1129_ & 2139095040u);
                                                let _e1131_ = (_e1130_ == 2139095040u);
                                                if _e1131_ {
                                                    if ((_e1129_ & 2147483647u) > 2139095040u) {
                                                        phi_2197_ = 0f;
                                                    } else {
                                                        if ((_e1129_ & 2147483648u) == 0u) {
                                                            phi_2196_ = 5f;
                                                        } else {
                                                            phi_2196_ = -5f;
                                                        }
                                                        let _e1148_ = phi_2196_;
                                                        phi_2197_ = _e1148_;
                                                    }
                                                    let _e1150_ = phi_2197_;
                                                    phi_2256_ = _e1150_;
                                                } else {
                                                    if (_e1128_ < -5f) {
                                                        phi_2255_ = -5f;
                                                    } else {
                                                        if (_e1128_ > 5f) {
                                                            phi_2254_ = 5f;
                                                        } else {
                                                            if _e1131_ {
                                                                phi_2248_ = true;
                                                            } else {
                                                                phi_2248_ = (_e1130_ == 0u);
                                                            }
                                                            let _e1136_ = phi_2248_;
                                                            phi_2254_ = bitcast<f32>(select(_e1129_, 0u, _e1136_));
                                                        }
                                                        let _e1140_ = phi_2254_;
                                                        phi_2255_ = _e1140_;
                                                    }
                                                    let _e1142_ = phi_2255_;
                                                    phi_2256_ = _e1142_;
                                                }
                                                let _e1152_ = phi_2256_;
                                                switch bitcast<i32>(_e1028_) {
                                                    case 0: {
                                                        phi_2267_ = _e168_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2267_ = _e168_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2267_ = _e168_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2267_ = _e168_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1159_ = phi_2267_;
                                                let _e1160_ = bitcast<u32>(_e1159_);
                                                let _e1161_ = (_e1160_ & 2139095040u);
                                                let _e1162_ = (_e1161_ == 2139095040u);
                                                if _e1162_ {
                                                    if ((_e1160_ & 2147483647u) > 2139095040u) {
                                                        phi_2333_ = 0f;
                                                    } else {
                                                        if ((_e1160_ & 2147483648u) == 0u) {
                                                            phi_2332_ = 16f;
                                                        } else {
                                                            phi_2332_ = 0f;
                                                        }
                                                        let _e1179_ = phi_2332_;
                                                        phi_2333_ = _e1179_;
                                                    }
                                                    let _e1181_ = phi_2333_;
                                                    phi_2392_ = _e1181_;
                                                } else {
                                                    if (_e1159_ < 0f) {
                                                        phi_2391_ = 0f;
                                                    } else {
                                                        if (_e1159_ > 16f) {
                                                            phi_2390_ = 16f;
                                                        } else {
                                                            if _e1162_ {
                                                                phi_2384_ = true;
                                                            } else {
                                                                phi_2384_ = (_e1161_ == 0u);
                                                            }
                                                            let _e1167_ = phi_2384_;
                                                            phi_2390_ = bitcast<f32>(select(_e1160_, 0u, _e1167_));
                                                        }
                                                        let _e1171_ = phi_2390_;
                                                        phi_2391_ = _e1171_;
                                                    }
                                                    let _e1173_ = phi_2391_;
                                                    phi_2392_ = _e1173_;
                                                }
                                                let _e1183_ = phi_2392_;
                                                if _e330_ {
                                                    switch bitcast<i32>(_e1028_) {
                                                        case 0: {
                                                            phi_2406_ = _e927_.member.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_2406_ = _e927_.member.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_2406_ = _e927_.member.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_2406_ = _e927_.member.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1190_ = phi_2406_;
                                                    let _e1191_ = bitcast<u32>(_e1190_);
                                                    let _e1192_ = (_e1191_ & 2139095040u);
                                                    if (_e1192_ == 2139095040u) {
                                                        phi_2417_ = true;
                                                    } else {
                                                        phi_2417_ = (_e1192_ == 0u);
                                                    }
                                                    let _e1196_ = phi_2417_;
                                                    phi_2423_ = bitcast<f32>(select(_e1191_, 0u, _e1196_));
                                                } else {
                                                    phi_2423_ = 0f;
                                                }
                                                let _e1200_ = phi_2423_;
                                                if _e330_ {
                                                    if _e123_ {
                                                        phi_2457_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_2440_ = _e927_.member_1_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2440_ = _e927_.member_1_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2440_ = _e927_.member_1_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2440_ = _e927_.member_1_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1207_ = phi_2440_;
                                                        let _e1208_ = bitcast<u32>(_e1207_);
                                                        let _e1209_ = (_e1208_ & 2139095040u);
                                                        if (_e1209_ == 2139095040u) {
                                                            phi_2451_ = true;
                                                        } else {
                                                            phi_2451_ = (_e1209_ == 0u);
                                                        }
                                                        let _e1213_ = phi_2451_;
                                                        phi_2457_ = bitcast<f32>(select(_e1208_, 0u, _e1213_));
                                                    }
                                                    let _e1217_ = phi_2457_;
                                                    phi_2458_ = _e1217_;
                                                } else {
                                                    phi_2458_ = f32();
                                                }
                                                let _e1219_ = phi_2458_;
                                                let _e1221_ = select(_e1219_, 0f, select(true, _e123_, _e330_));
                                                if _e127_ {
                                                    if (_e1121_ == 0f) {
                                                        let _e1223_ = (_e1152_ == 0f);
                                                        if _e1223_ {
                                                            phi_2476_ = (_e1183_ == 0f);
                                                        } else {
                                                            phi_2476_ = bool();
                                                        }
                                                        let _e1226_ = phi_2476_;
                                                        phi_2478_ = _e1226_;
                                                        phi_2479_ = select(true, false, _e1223_);
                                                    } else {
                                                        phi_2478_ = bool();
                                                        phi_2479_ = true;
                                                    }
                                                    let _e1229_ = phi_2478_;
                                                    let _e1231_ = phi_2479_;
                                                    let _e1232_ = select(_e1229_, false, _e1231_);
                                                    if _e1232_ {
                                                        phi_8282_ = _e1004_;
                                                        phi_5173_ = vec4<f32>();
                                                        phi_5174_ = vec4<f32>();
                                                        phi_5175_ = vec4<f32>();
                                                        phi_5176_ = vec4<f32>();
                                                        phi_5177_ = vec4<f32>();
                                                        phi_5178_ = vec4<f32>();
                                                        phi_5179_ = vec4<f32>();
                                                        phi_5180_ = vec4<f32>();
                                                        phi_5181_ = vec4<f32>();
                                                        phi_5182_ = vec4<f32>();
                                                    } else {
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_2497_ = _e1002_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2497_ = _e1002_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2497_ = _e1002_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2497_ = _e1002_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1239_ = phi_2497_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_2508_ = _e1000_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2508_ = _e1000_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2508_ = _e1000_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2508_ = _e1000_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1246_ = phi_2508_;
                                                        let _e1247_ = bitcast<u32>(_e1239_);
                                                        let _e1248_ = (_e1247_ & 2139095040u);
                                                        let _e1249_ = (_e1248_ == 2139095040u);
                                                        if _e1249_ {
                                                            if ((_e1247_ & 2147483647u) > 2139095040u) {
                                                                phi_2575_ = 0f;
                                                            } else {
                                                                if ((_e1247_ & 2147483648u) == 0u) {
                                                                    phi_2574_ = 64f;
                                                                } else {
                                                                    phi_2574_ = -64f;
                                                                }
                                                                let _e1266_ = phi_2574_;
                                                                phi_2575_ = _e1266_;
                                                            }
                                                            let _e1268_ = phi_2575_;
                                                            phi_2634_ = _e1268_;
                                                        } else {
                                                            if (_e1239_ < -64f) {
                                                                phi_2633_ = -64f;
                                                            } else {
                                                                if (_e1239_ > 64f) {
                                                                    phi_2632_ = 64f;
                                                                } else {
                                                                    if _e1249_ {
                                                                        phi_2626_ = true;
                                                                    } else {
                                                                        phi_2626_ = (_e1248_ == 0u);
                                                                    }
                                                                    let _e1254_ = phi_2626_;
                                                                    phi_2632_ = bitcast<f32>(select(_e1247_, 0u, _e1254_));
                                                                }
                                                                let _e1258_ = phi_2632_;
                                                                phi_2633_ = _e1258_;
                                                            }
                                                            let _e1260_ = phi_2633_;
                                                            phi_2634_ = _e1260_;
                                                        }
                                                        let _e1270_ = phi_2634_;
                                                        let _e1271_ = bitcast<u32>(_e1246_);
                                                        let _e1272_ = (_e1271_ & 2139095040u);
                                                        let _e1273_ = (_e1272_ == 2139095040u);
                                                        if _e1273_ {
                                                            if ((_e1271_ & 2147483647u) > 2139095040u) {
                                                                phi_2701_ = 0f;
                                                            } else {
                                                                if ((_e1271_ & 2147483648u) == 0u) {
                                                                    phi_2700_ = 64f;
                                                                } else {
                                                                    phi_2700_ = -64f;
                                                                }
                                                                let _e1290_ = phi_2700_;
                                                                phi_2701_ = _e1290_;
                                                            }
                                                            let _e1292_ = phi_2701_;
                                                            phi_2760_ = _e1292_;
                                                        } else {
                                                            if (_e1246_ < -64f) {
                                                                phi_2759_ = -64f;
                                                            } else {
                                                                if (_e1246_ > 64f) {
                                                                    phi_2758_ = 64f;
                                                                } else {
                                                                    if _e1273_ {
                                                                        phi_2752_ = true;
                                                                    } else {
                                                                        phi_2752_ = (_e1272_ == 0u);
                                                                    }
                                                                    let _e1278_ = phi_2752_;
                                                                    phi_2758_ = bitcast<f32>(select(_e1271_, 0u, _e1278_));
                                                                }
                                                                let _e1282_ = phi_2758_;
                                                                phi_2759_ = _e1282_;
                                                            }
                                                            let _e1284_ = phi_2759_;
                                                            phi_2760_ = _e1284_;
                                                        }
                                                        let _e1294_ = phi_2760_;
                                                        let _e1297_ = ((_e1121_ * _e1270_) + (_e1152_ * _e1294_));
                                                        let _e1299_ = select(-5f, _e1297_, (_e1297_ >= -5f));
                                                        let _e1301_ = select(5f, _e1299_, (_e1299_ <= 5f));
                                                        let _e1303_ = bitcast<u32>((_e1301_ + 12582912f));
                                                        let _e1307_ = (_e1301_ - f32((bitcast<i32>(_e1303_) - 1262485504i)));
                                                        let _e1323_ = (_e1059_ * (bitcast<f32>(((_e1303_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1307_)) * _e1307_)) * _e1307_)) * _e1307_)) * _e1307_))));
                                                        let _e1324_ = bitcast<u32>(_e1323_);
                                                        let _e1325_ = (_e1324_ & 2139095040u);
                                                        let _e1326_ = (_e1325_ == 2139095040u);
                                                        if _e1326_ {
                                                            if ((_e1324_ & 2147483647u) > 2139095040u) {
                                                                phi_2868_ = 0.00001f;
                                                            } else {
                                                                if ((_e1324_ & 2147483648u) == 0u) {
                                                                    phi_2867_ = 64f;
                                                                } else {
                                                                    phi_2867_ = 0.00001f;
                                                                }
                                                                let _e1343_ = phi_2867_;
                                                                phi_2868_ = _e1343_;
                                                            }
                                                            let _e1345_ = phi_2868_;
                                                            phi_2927_ = _e1345_;
                                                        } else {
                                                            if (_e1323_ < 0.00001f) {
                                                                phi_2926_ = 0.00001f;
                                                            } else {
                                                                if (_e1323_ > 64f) {
                                                                    phi_2925_ = 64f;
                                                                } else {
                                                                    if _e1326_ {
                                                                        phi_2919_ = true;
                                                                    } else {
                                                                        phi_2919_ = (_e1325_ == 0u);
                                                                    }
                                                                    let _e1331_ = phi_2919_;
                                                                    phi_2925_ = bitcast<f32>(select(_e1324_, 0u, _e1331_));
                                                                }
                                                                let _e1335_ = phi_2925_;
                                                                phi_2926_ = _e1335_;
                                                            }
                                                            let _e1337_ = phi_2926_;
                                                            phi_2927_ = _e1337_;
                                                        }
                                                        let _e1347_ = phi_2927_;
                                                        let _e1351_ = (_e1090_ + (_e1183_ * select(0f, _e1270_, (_e1270_ > 0f))));
                                                        let _e1352_ = bitcast<u32>(_e1351_);
                                                        let _e1353_ = (_e1352_ & 2139095040u);
                                                        let _e1354_ = (_e1353_ == 2139095040u);
                                                        if _e1354_ {
                                                            if ((_e1352_ & 2147483647u) > 2139095040u) {
                                                                phi_3004_ = 0f;
                                                            } else {
                                                                if ((_e1352_ & 2147483648u) == 0u) {
                                                                    phi_3003_ = 64f;
                                                                } else {
                                                                    phi_3003_ = 0f;
                                                                }
                                                                let _e1371_ = phi_3003_;
                                                                phi_3004_ = _e1371_;
                                                            }
                                                            let _e1373_ = phi_3004_;
                                                            phi_3063_ = _e1373_;
                                                        } else {
                                                            if (_e1351_ < 0f) {
                                                                phi_3062_ = 0f;
                                                            } else {
                                                                if (_e1351_ > 64f) {
                                                                    phi_3061_ = 64f;
                                                                } else {
                                                                    if _e1354_ {
                                                                        phi_3055_ = true;
                                                                    } else {
                                                                        phi_3055_ = (_e1353_ == 0u);
                                                                    }
                                                                    let _e1359_ = phi_3055_;
                                                                    phi_3061_ = bitcast<f32>(select(_e1352_, 0u, _e1359_));
                                                                }
                                                                let _e1363_ = phi_3061_;
                                                                phi_3062_ = _e1363_;
                                                            }
                                                            let _e1365_ = phi_3062_;
                                                            phi_3063_ = _e1365_;
                                                        }
                                                        let _e1375_ = phi_3063_;
                                                        let _e1378_ = (1f + (_e1347_ * (_e1347_ + _e1375_)));
                                                        let _e1381_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1378_)));
                                                        let _e1385_ = (_e1381_ + (_e1381_ * (1f - (_e1378_ * _e1381_))));
                                                        let _e1389_ = (_e1385_ + (_e1385_ * (1f - (_e1378_ * _e1385_))));
                                                        let _e1390_ = (_e1347_ * _e1389_);
                                                        let _e1391_ = (_e1347_ * _e1390_);
                                                        if _e330_ {
                                                            let _e1392_ = (_e1390_ + _e1390_);
                                                            let _e1393_ = (_e1391_ + _e1391_);
                                                            phi_3093_ = type_19_(((_e1389_ + _e1389_) - 1f), -(_e1392_), _e1392_, (1f - _e1393_), (_e1392_ * _e1200_), (_e1393_ * _e1200_));
                                                        } else {
                                                            phi_3093_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1402_ = phi_3093_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_3104_ = _e1012_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3104_ = _e1012_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3104_ = _e1012_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3104_ = _e1012_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1409_ = phi_3104_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_3115_ = _e1010_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3115_ = _e1010_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3115_ = _e1010_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3115_ = _e1010_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1416_ = phi_3115_;
                                                        let _e1418_ = (_e98_ & 255u);
                                                        let _e1420_ = (_e1418_ >> bitcast<u32>(1i));
                                                        let _e1422_ = ((_e1418_ & 1u) != 0u);
                                                        if _e1422_ {
                                                        } else {
                                                            let _e1423_ = (_e1420_ & 127u);
                                                            if (_e1423_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1423_] = _e1402_.member;
                                                            let _e1428_ = (128u + _e1423_);
                                                            if (_e1428_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1428_] = _e1402_.member_1_;
                                                            let _e1432_ = (256u + _e1423_);
                                                            if (_e1432_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1432_] = _e1402_.member_2_;
                                                            let _e1436_ = (384u + _e1423_);
                                                            if (_e1436_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1436_] = _e1402_.member_3_;
                                                            let _e1440_ = (512u + _e1423_);
                                                            if (_e1440_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1440_] = _e1402_.member_4_;
                                                            let _e1444_ = (640u + _e1423_);
                                                            if (_e1444_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1444_] = _e1402_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1422_ {
                                                            let _e1447_ = (_e1420_ & 127u);
                                                            if (_e1447_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1450_ = scan_scratch[_e1447_];
                                                            let _e1451_ = (128u + _e1447_);
                                                            if (_e1451_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1454_ = scan_scratch[_e1451_];
                                                            let _e1455_ = (256u + _e1447_);
                                                            if (_e1455_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1458_ = scan_scratch[_e1455_];
                                                            let _e1459_ = (384u + _e1447_);
                                                            if (_e1459_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1462_ = scan_scratch[_e1459_];
                                                            let _e1463_ = (512u + _e1447_);
                                                            if (_e1463_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1466_ = scan_scratch[_e1463_];
                                                            let _e1467_ = (640u + _e1447_);
                                                            if (_e1467_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1470_ = scan_scratch[_e1467_];
                                                            phi_3261_ = type_19_(((_e1402_.member * _e1450_) + (_e1402_.member_1_ * _e1458_)), ((_e1402_.member * _e1454_) + (_e1402_.member_1_ * _e1462_)), ((_e1402_.member_2_ * _e1450_) + (_e1402_.member_3_ * _e1458_)), ((_e1402_.member_2_ * _e1454_) + (_e1402_.member_3_ * _e1462_)), (((_e1402_.member * _e1466_) + (_e1402_.member_1_ * _e1470_)) + _e1402_.member_4_), (((_e1402_.member_2_ * _e1466_) + (_e1402_.member_3_ * _e1470_)) + _e1402_.member_5_));
                                                            phi_3262_ = type_19_(_e1450_, _e1454_, _e1458_, _e1462_, _e1466_, _e1470_);
                                                        } else {
                                                            phi_3261_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_3262_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1500_ = phi_3261_;
                                                        let _e1502_ = phi_3262_;
                                                        workgroupBarrier();
                                                        if _e1422_ {
                                                            let _e1503_ = (_e1420_ & 127u);
                                                            if (_e1503_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1503_] = _e1500_.member;
                                                            let _e1508_ = (128u + _e1503_);
                                                            if (_e1508_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1508_] = _e1500_.member_1_;
                                                            let _e1512_ = (256u + _e1503_);
                                                            if (_e1512_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1512_] = _e1500_.member_2_;
                                                            let _e1516_ = (384u + _e1503_);
                                                            if (_e1516_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1516_] = _e1500_.member_3_;
                                                            let _e1520_ = (512u + _e1503_);
                                                            if (_e1520_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1520_] = _e1500_.member_4_;
                                                            let _e1524_ = (640u + _e1503_);
                                                            if (_e1524_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1524_] = _e1500_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        let _e1527_ = (_e1418_ < 128u);
                                                        if _e1527_ {
                                                            let _e1528_ = (_e1418_ & 127u);
                                                            if (_e1528_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1531_ = scan_scratch[_e1528_];
                                                            let _e1532_ = (128u + _e1528_);
                                                            if (_e1532_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1535_ = scan_scratch[_e1532_];
                                                            let _e1536_ = (256u + _e1528_);
                                                            if (_e1536_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1539_ = scan_scratch[_e1536_];
                                                            let _e1540_ = (384u + _e1528_);
                                                            if (_e1540_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1543_ = scan_scratch[_e1540_];
                                                            let _e1544_ = (512u + _e1528_);
                                                            if (_e1544_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1547_ = scan_scratch[_e1544_];
                                                            let _e1548_ = (640u + _e1528_);
                                                            if (_e1548_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1551_ = scan_scratch[_e1548_];
                                                            phi_3368_ = type_19_(_e1531_, _e1535_, _e1539_, _e1543_, _e1547_, _e1551_);
                                                        } else {
                                                            phi_3368_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1554_ = phi_3368_;
                                                        phi_3370_ = 1u;
                                                        phi_3373_ = _e1554_;
                                                        loop {
                                                            let _e1556_ = phi_3370_;
                                                            let _e1558_ = phi_3373_;
                                                            let _e1559_ = (_e1556_ < 128u);
                                                            if _e1559_ {
                                                                if _e1527_ {
                                                                    let _e1560_ = (_e1418_ >= _e1556_);
                                                                    if _e1560_ {
                                                                        let _e1562_ = ((_e1418_ - _e1556_) & 127u);
                                                                        if (_e1562_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1565_ = scan_scratch[_e1562_];
                                                                        let _e1566_ = (128u + _e1562_);
                                                                        if (_e1566_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1569_ = scan_scratch[_e1566_];
                                                                        let _e1570_ = (256u + _e1562_);
                                                                        if (_e1570_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1573_ = scan_scratch[_e1570_];
                                                                        let _e1574_ = (384u + _e1562_);
                                                                        if (_e1574_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1577_ = scan_scratch[_e1574_];
                                                                        let _e1578_ = (512u + _e1562_);
                                                                        if (_e1578_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1581_ = scan_scratch[_e1578_];
                                                                        let _e1582_ = (640u + _e1562_);
                                                                        if (_e1582_ < 1024u) {
                                                                        } else {
                                                                            phi_7816_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1585_ = scan_scratch[_e1582_];
                                                                        phi_3473_ = type_19_(((_e1558_.member * _e1565_) + (_e1558_.member_1_ * _e1573_)), ((_e1558_.member * _e1569_) + (_e1558_.member_1_ * _e1577_)), ((_e1558_.member_2_ * _e1565_) + (_e1558_.member_3_ * _e1573_)), ((_e1558_.member_2_ * _e1569_) + (_e1558_.member_3_ * _e1577_)), (((_e1558_.member * _e1581_) + (_e1558_.member_1_ * _e1585_)) + _e1558_.member_4_), (((_e1558_.member_2_ * _e1581_) + (_e1558_.member_3_ * _e1585_)) + _e1558_.member_5_));
                                                                    } else {
                                                                        phi_3473_ = type_19_();
                                                                    }
                                                                    let _e1614_ = phi_3473_;
                                                                    phi_3475_ = _e1614_;
                                                                    phi_3476_ = select(true, false, _e1560_);
                                                                } else {
                                                                    phi_3475_ = type_19_();
                                                                    phi_3476_ = true;
                                                                }
                                                                let _e1617_ = phi_3475_;
                                                                let _e1619_ = phi_3476_;
                                                                if _e1619_ {
                                                                    phi_3480_ = _e1558_;
                                                                } else {
                                                                    phi_3480_ = _e1617_;
                                                                }
                                                                let _e1621_ = phi_3480_;
                                                                workgroupBarrier();
                                                                if _e1527_ {
                                                                    let _e1622_ = (_e1418_ & 127u);
                                                                    if (_e1622_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1622_] = _e1621_.member;
                                                                    let _e1627_ = (128u + _e1622_);
                                                                    if (_e1627_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1627_] = _e1621_.member_1_;
                                                                    let _e1631_ = (256u + _e1622_);
                                                                    if (_e1631_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1631_] = _e1621_.member_2_;
                                                                    let _e1635_ = (384u + _e1622_);
                                                                    if (_e1635_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1635_] = _e1621_.member_3_;
                                                                    let _e1639_ = (512u + _e1622_);
                                                                    if (_e1639_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1639_] = _e1621_.member_4_;
                                                                    let _e1643_ = (640u + _e1622_);
                                                                    if (_e1643_ < 1024u) {
                                                                    } else {
                                                                        phi_7816_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1643_] = _e1621_.member_5_;
                                                                    phi_3533_ = _e1621_;
                                                                } else {
                                                                    phi_3533_ = _e1558_;
                                                                }
                                                                let _e1647_ = phi_3533_;
                                                                workgroupBarrier();
                                                                phi_3371_ = (_e1556_ << bitcast<u32>(1i));
                                                                phi_3374_ = _e1647_;
                                                            } else {
                                                                phi_3371_ = u32();
                                                                phi_3374_ = type_19_();
                                                            }
                                                            let _e1651_ = phi_3371_;
                                                            let _e1653_ = phi_3374_;
                                                            phi_3370_ = _e1651_;
                                                            phi_3373_ = _e1653_;
                                                            phi_7816_ = _e1004_;
                                                            if !(_e1559_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e1656_ = phi_7816_;
                                                        phi_8317_ = _e1656_;
                                                        if _e1656_ {
                                                            break;
                                                        }
                                                        let _e1657_ = (_e1420_ == 0u);
                                                        if _e1657_ {
                                                            phi_3597_ = array<f32, 2>(_e1409_, _e1416_);
                                                        } else {
                                                            let _e1659_ = ((_e1420_ - 1u) & 127u);
                                                            if (_e1659_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1662_ = scan_scratch[_e1659_];
                                                            let _e1663_ = (128u + _e1659_);
                                                            if (_e1663_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1666_ = scan_scratch[_e1663_];
                                                            let _e1667_ = (256u + _e1659_);
                                                            if (_e1667_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1670_ = scan_scratch[_e1667_];
                                                            let _e1671_ = (384u + _e1659_);
                                                            if (_e1671_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1674_ = scan_scratch[_e1671_];
                                                            let _e1675_ = (512u + _e1659_);
                                                            if (_e1675_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1678_ = scan_scratch[_e1675_];
                                                            let _e1679_ = (640u + _e1659_);
                                                            if (_e1679_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e1682_ = scan_scratch[_e1679_];
                                                            phi_3597_ = array<f32, 2>((((_e1662_ * _e1409_) + (_e1666_ * _e1416_)) + _e1678_), (((_e1670_ * _e1409_) + (_e1674_ * _e1416_)) + _e1682_));
                                                        }
                                                        let _e1693_ = phi_3597_;
                                                        if _e1422_ {
                                                            phi_3620_ = array<f32, 2>((((_e1502_.member * _e1693_[0]) + (_e1502_.member_1_ * _e1693_[1])) + _e1502_.member_4_), (((_e1502_.member_2_ * _e1693_[0]) + (_e1502_.member_3_ * _e1693_[1])) + _e1502_.member_5_));
                                                        } else {
                                                            phi_3620_ = _e1693_;
                                                        }
                                                        let _e1712_ = phi_3620_;
                                                        workgroupBarrier();
                                                        let _e1713_ = (_e336_ == 0u);
                                                        if _e1713_ {
                                                            phi_3631_ = 0u;
                                                        } else {
                                                            if (_e336_ <= 256u) {
                                                                phi_3630_ = (_e336_ - 1u);
                                                            } else {
                                                                phi_3630_ = 255u;
                                                            }
                                                            let _e1717_ = phi_3630_;
                                                            phi_3631_ = _e1717_;
                                                        }
                                                        let _e1719_ = phi_3631_;
                                                        if _e1713_ {
                                                            if (_e1418_ == 0u) {
                                                                scan_scratch[0] = _e1409_;
                                                                scan_scratch[1] = _e1416_;
                                                            }
                                                        } else {
                                                            if (_e1418_ == _e1719_) {
                                                                let _e1737_ = bitcast<u32>((((_e1402_.member * _e1712_[0]) + (_e1402_.member_1_ * _e1712_[1])) + _e1402_.member_4_));
                                                                let _e1738_ = (_e1737_ & 2139095040u);
                                                                if (_e1738_ == 2139095040u) {
                                                                    phi_3674_ = true;
                                                                } else {
                                                                    phi_3674_ = (_e1738_ == 0u);
                                                                }
                                                                let _e1742_ = phi_3674_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e1737_, 0u, _e1742_));
                                                                let _e1746_ = bitcast<u32>((((_e1402_.member_2_ * _e1712_[0]) + (_e1402_.member_3_ * _e1712_[1])) + _e1402_.member_5_));
                                                                let _e1747_ = (_e1746_ & 2139095040u);
                                                                if (_e1747_ == 2139095040u) {
                                                                    phi_3691_ = true;
                                                                } else {
                                                                    phi_3691_ = (_e1747_ == 0u);
                                                                }
                                                                let _e1751_ = phi_3691_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e1746_, 0u, _e1751_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        let _e1759_ = scan_scratch[0];
                                                        let _e1761_ = scan_scratch[1];
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_3712_ = vec4<f32>(_e1759_, _e1012_.y, _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3712_ = vec4<f32>(_e1012_.x, _e1759_, _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3712_ = vec4<f32>(_e1012_.x, _e1012_.y, _e1759_, _e1012_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3712_ = vec4<f32>(_e1012_.x, _e1012_.y, _e1012_.z, _e1759_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1784_ = phi_3712_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_3723_ = vec4<f32>(_e1761_, _e1010_.y, _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3723_ = vec4<f32>(_e1010_.x, _e1761_, _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3723_ = vec4<f32>(_e1010_.x, _e1010_.y, _e1761_, _e1010_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3723_ = vec4<f32>(_e1010_.x, _e1010_.y, _e1010_.z, _e1761_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1807_ = phi_3723_;
                                                        if _e330_ {
                                                            let _e1809_ = (_e1200_ - _e1712_[1]);
                                                            let _e1813_ = ((_e1389_ * _e1712_[0]) + (_e1390_ * _e1809_));
                                                            let _e1817_ = ((_e1712_[1] + (_e1390_ * _e1712_[0])) + (_e1391_ * _e1809_));
                                                            let _e1821_ = bitcast<u32>(_e1817_);
                                                            let _e1822_ = (_e1821_ & 2139095040u);
                                                            if (_e1822_ == 2139095040u) {
                                                                phi_3752_ = true;
                                                            } else {
                                                                phi_3752_ = (_e1822_ == 0u);
                                                            }
                                                            let _e1826_ = phi_3752_;
                                                            let _e1828_ = bitcast<f32>(select(_e1821_, 0u, _e1826_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_3768_ = vec4<f32>(_e1828_, _e1024_.y, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3768_ = vec4<f32>(_e1024_.x, _e1828_, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3768_ = vec4<f32>(_e1024_.x, _e1024_.y, _e1828_, _e1024_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3768_ = vec4<f32>(_e1024_.x, _e1024_.y, _e1024_.z, _e1828_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1851_ = phi_3768_;
                                                            let _e1852_ = bitcast<u32>(_e1813_);
                                                            let _e1853_ = (_e1852_ & 2139095040u);
                                                            if (_e1853_ == 2139095040u) {
                                                                phi_3779_ = true;
                                                            } else {
                                                                phi_3779_ = (_e1853_ == 0u);
                                                            }
                                                            let _e1857_ = phi_3779_;
                                                            let _e1859_ = bitcast<f32>(select(_e1852_, 0u, _e1857_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_3795_ = vec4<f32>(_e1859_, _e1022_.y, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3795_ = vec4<f32>(_e1022_.x, _e1859_, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3795_ = vec4<f32>(_e1022_.x, _e1022_.y, _e1859_, _e1022_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3795_ = vec4<f32>(_e1022_.x, _e1022_.y, _e1022_.z, _e1859_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1882_ = phi_3795_;
                                                            let _e1883_ = bitcast<u32>(((_e1200_ - (_e1375_ * _e1813_)) - _e1817_));
                                                            let _e1884_ = (_e1883_ & 2139095040u);
                                                            if (_e1884_ == 2139095040u) {
                                                                phi_3806_ = true;
                                                            } else {
                                                                phi_3806_ = (_e1884_ == 0u);
                                                            }
                                                            let _e1888_ = phi_3806_;
                                                            let _e1890_ = bitcast<f32>(select(_e1883_, 0u, _e1888_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_3822_ = vec4<f32>(_e1890_, _e1020_.y, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3822_ = vec4<f32>(_e1020_.x, _e1890_, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3822_ = vec4<f32>(_e1020_.x, _e1020_.y, _e1890_, _e1020_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3822_ = vec4<f32>(_e1020_.x, _e1020_.y, _e1020_.z, _e1890_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1913_ = phi_3822_;
                                                            phi_3823_ = _e1913_;
                                                            phi_3824_ = _e1882_;
                                                            phi_3825_ = _e1851_;
                                                        } else {
                                                            phi_3823_ = _e1020_;
                                                            phi_3824_ = _e1022_;
                                                            phi_3825_ = _e1024_;
                                                        }
                                                        let _e1915_ = phi_3823_;
                                                        let _e1917_ = phi_3824_;
                                                        let _e1919_ = phi_3825_;
                                                        if _e123_ {
                                                            phi_8283_ = _e1656_;
                                                            phi_5168_ = _e1006_;
                                                            phi_5169_ = _e1008_;
                                                            phi_5170_ = _e1014_;
                                                            phi_5171_ = _e1016_;
                                                            phi_5172_ = _e1018_;
                                                        } else {
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_3839_ = _e1001_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3839_ = _e1001_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3839_ = _e1001_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3839_ = _e1001_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1926_ = phi_3839_;
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_3850_ = _e999_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3850_ = _e999_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3850_ = _e999_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3850_ = _e999_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1933_ = phi_3850_;
                                                            let _e1934_ = bitcast<u32>(_e1926_);
                                                            let _e1935_ = (_e1934_ & 2139095040u);
                                                            let _e1936_ = (_e1935_ == 2139095040u);
                                                            if _e1936_ {
                                                                if ((_e1934_ & 2147483647u) > 2139095040u) {
                                                                    phi_3917_ = 0f;
                                                                } else {
                                                                    if ((_e1934_ & 2147483648u) == 0u) {
                                                                        phi_3916_ = 64f;
                                                                    } else {
                                                                        phi_3916_ = -64f;
                                                                    }
                                                                    let _e1953_ = phi_3916_;
                                                                    phi_3917_ = _e1953_;
                                                                }
                                                                let _e1955_ = phi_3917_;
                                                                phi_3976_ = _e1955_;
                                                            } else {
                                                                if (_e1926_ < -64f) {
                                                                    phi_3975_ = -64f;
                                                                } else {
                                                                    if (_e1926_ > 64f) {
                                                                        phi_3974_ = 64f;
                                                                    } else {
                                                                        if _e1936_ {
                                                                            phi_3968_ = true;
                                                                        } else {
                                                                            phi_3968_ = (_e1935_ == 0u);
                                                                        }
                                                                        let _e1941_ = phi_3968_;
                                                                        phi_3974_ = bitcast<f32>(select(_e1934_, 0u, _e1941_));
                                                                    }
                                                                    let _e1945_ = phi_3974_;
                                                                    phi_3975_ = _e1945_;
                                                                }
                                                                let _e1947_ = phi_3975_;
                                                                phi_3976_ = _e1947_;
                                                            }
                                                            let _e1957_ = phi_3976_;
                                                            let _e1958_ = bitcast<u32>(_e1933_);
                                                            let _e1959_ = (_e1958_ & 2139095040u);
                                                            let _e1960_ = (_e1959_ == 2139095040u);
                                                            if _e1960_ {
                                                                if ((_e1958_ & 2147483647u) > 2139095040u) {
                                                                    phi_4043_ = 0f;
                                                                } else {
                                                                    if ((_e1958_ & 2147483648u) == 0u) {
                                                                        phi_4042_ = 64f;
                                                                    } else {
                                                                        phi_4042_ = -64f;
                                                                    }
                                                                    let _e1977_ = phi_4042_;
                                                                    phi_4043_ = _e1977_;
                                                                }
                                                                let _e1979_ = phi_4043_;
                                                                phi_4102_ = _e1979_;
                                                            } else {
                                                                if (_e1933_ < -64f) {
                                                                    phi_4101_ = -64f;
                                                                } else {
                                                                    if (_e1933_ > 64f) {
                                                                        phi_4100_ = 64f;
                                                                    } else {
                                                                        if _e1960_ {
                                                                            phi_4094_ = true;
                                                                        } else {
                                                                            phi_4094_ = (_e1959_ == 0u);
                                                                        }
                                                                        let _e1965_ = phi_4094_;
                                                                        phi_4100_ = bitcast<f32>(select(_e1958_, 0u, _e1965_));
                                                                    }
                                                                    let _e1969_ = phi_4100_;
                                                                    phi_4101_ = _e1969_;
                                                                }
                                                                let _e1971_ = phi_4101_;
                                                                phi_4102_ = _e1971_;
                                                            }
                                                            let _e1981_ = phi_4102_;
                                                            let _e1984_ = ((_e1121_ * _e1957_) + (_e1152_ * _e1981_));
                                                            let _e1986_ = select(-5f, _e1984_, (_e1984_ >= -5f));
                                                            let _e1988_ = select(5f, _e1986_, (_e1986_ <= 5f));
                                                            let _e1990_ = bitcast<u32>((_e1988_ + 12582912f));
                                                            let _e1994_ = (_e1988_ - f32((bitcast<i32>(_e1990_) - 1262485504i)));
                                                            let _e2010_ = (_e1059_ * (bitcast<f32>(((_e1990_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1994_)) * _e1994_)) * _e1994_)) * _e1994_)) * _e1994_))));
                                                            let _e2011_ = bitcast<u32>(_e2010_);
                                                            let _e2012_ = (_e2011_ & 2139095040u);
                                                            let _e2013_ = (_e2012_ == 2139095040u);
                                                            if _e2013_ {
                                                                if ((_e2011_ & 2147483647u) > 2139095040u) {
                                                                    phi_4210_ = 0.00001f;
                                                                } else {
                                                                    if ((_e2011_ & 2147483648u) == 0u) {
                                                                        phi_4209_ = 64f;
                                                                    } else {
                                                                        phi_4209_ = 0.00001f;
                                                                    }
                                                                    let _e2030_ = phi_4209_;
                                                                    phi_4210_ = _e2030_;
                                                                }
                                                                let _e2032_ = phi_4210_;
                                                                phi_4269_ = _e2032_;
                                                            } else {
                                                                if (_e2010_ < 0.00001f) {
                                                                    phi_4268_ = 0.00001f;
                                                                } else {
                                                                    if (_e2010_ > 64f) {
                                                                        phi_4267_ = 64f;
                                                                    } else {
                                                                        if _e2013_ {
                                                                            phi_4261_ = true;
                                                                        } else {
                                                                            phi_4261_ = (_e2012_ == 0u);
                                                                        }
                                                                        let _e2018_ = phi_4261_;
                                                                        phi_4267_ = bitcast<f32>(select(_e2011_, 0u, _e2018_));
                                                                    }
                                                                    let _e2022_ = phi_4267_;
                                                                    phi_4268_ = _e2022_;
                                                                }
                                                                let _e2024_ = phi_4268_;
                                                                phi_4269_ = _e2024_;
                                                            }
                                                            let _e2034_ = phi_4269_;
                                                            let _e2038_ = (_e1090_ + (_e1183_ * select(0f, _e1957_, (_e1957_ > 0f))));
                                                            let _e2039_ = bitcast<u32>(_e2038_);
                                                            let _e2040_ = (_e2039_ & 2139095040u);
                                                            let _e2041_ = (_e2040_ == 2139095040u);
                                                            if _e2041_ {
                                                                if ((_e2039_ & 2147483647u) > 2139095040u) {
                                                                    phi_4346_ = 0f;
                                                                } else {
                                                                    if ((_e2039_ & 2147483648u) == 0u) {
                                                                        phi_4345_ = 64f;
                                                                    } else {
                                                                        phi_4345_ = 0f;
                                                                    }
                                                                    let _e2058_ = phi_4345_;
                                                                    phi_4346_ = _e2058_;
                                                                }
                                                                let _e2060_ = phi_4346_;
                                                                phi_4405_ = _e2060_;
                                                            } else {
                                                                if (_e2038_ < 0f) {
                                                                    phi_4404_ = 0f;
                                                                } else {
                                                                    if (_e2038_ > 64f) {
                                                                        phi_4403_ = 64f;
                                                                    } else {
                                                                        if _e2041_ {
                                                                            phi_4397_ = true;
                                                                        } else {
                                                                            phi_4397_ = (_e2040_ == 0u);
                                                                        }
                                                                        let _e2046_ = phi_4397_;
                                                                        phi_4403_ = bitcast<f32>(select(_e2039_, 0u, _e2046_));
                                                                    }
                                                                    let _e2050_ = phi_4403_;
                                                                    phi_4404_ = _e2050_;
                                                                }
                                                                let _e2052_ = phi_4404_;
                                                                phi_4405_ = _e2052_;
                                                            }
                                                            let _e2062_ = phi_4405_;
                                                            let _e2065_ = (1f + (_e2034_ * (_e2034_ + _e2062_)));
                                                            let _e2068_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2065_)));
                                                            let _e2072_ = (_e2068_ + (_e2068_ * (1f - (_e2065_ * _e2068_))));
                                                            let _e2076_ = (_e2072_ + (_e2072_ * (1f - (_e2065_ * _e2072_))));
                                                            let _e2077_ = (_e2034_ * _e2076_);
                                                            let _e2078_ = (_e2034_ * _e2077_);
                                                            if _e330_ {
                                                                let _e2079_ = (_e2077_ + _e2077_);
                                                                let _e2080_ = (_e2078_ + _e2078_);
                                                                phi_4435_ = type_19_(((_e2076_ + _e2076_) - 1f), -(_e2079_), _e2079_, (1f - _e2080_), (_e2079_ * _e1221_), (_e2080_ * _e1221_));
                                                            } else {
                                                                phi_4435_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2089_ = phi_4435_;
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_4446_ = _e1008_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4446_ = _e1008_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4446_ = _e1008_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4446_ = _e1008_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2096_ = phi_4446_;
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_4457_ = _e1006_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4457_ = _e1006_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4457_ = _e1006_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4457_ = _e1006_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2103_ = phi_4457_;
                                                            if _e1422_ {
                                                            } else {
                                                                let _e2105_ = (_e1420_ & 127u);
                                                                if (_e2105_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2105_] = _e2089_.member;
                                                                let _e2110_ = (128u + _e2105_);
                                                                if (_e2110_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2110_] = _e2089_.member_1_;
                                                                let _e2114_ = (256u + _e2105_);
                                                                if (_e2114_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2114_] = _e2089_.member_2_;
                                                                let _e2118_ = (384u + _e2105_);
                                                                if (_e2118_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2118_] = _e2089_.member_3_;
                                                                let _e2122_ = (512u + _e2105_);
                                                                if (_e2122_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2122_] = _e2089_.member_4_;
                                                                let _e2126_ = (640u + _e2105_);
                                                                if (_e2126_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2126_] = _e2089_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e1422_ {
                                                                let _e2129_ = (_e1420_ & 127u);
                                                                if (_e2129_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2132_ = scan_scratch[_e2129_];
                                                                let _e2133_ = (128u + _e2129_);
                                                                if (_e2133_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2136_ = scan_scratch[_e2133_];
                                                                let _e2137_ = (256u + _e2129_);
                                                                if (_e2137_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2140_ = scan_scratch[_e2137_];
                                                                let _e2141_ = (384u + _e2129_);
                                                                if (_e2141_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2144_ = scan_scratch[_e2141_];
                                                                let _e2145_ = (512u + _e2129_);
                                                                if (_e2145_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2148_ = scan_scratch[_e2145_];
                                                                let _e2149_ = (640u + _e2129_);
                                                                if (_e2149_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2152_ = scan_scratch[_e2149_];
                                                                phi_4603_ = type_19_(((_e2089_.member * _e2132_) + (_e2089_.member_1_ * _e2140_)), ((_e2089_.member * _e2136_) + (_e2089_.member_1_ * _e2144_)), ((_e2089_.member_2_ * _e2132_) + (_e2089_.member_3_ * _e2140_)), ((_e2089_.member_2_ * _e2136_) + (_e2089_.member_3_ * _e2144_)), (((_e2089_.member * _e2148_) + (_e2089_.member_1_ * _e2152_)) + _e2089_.member_4_), (((_e2089_.member_2_ * _e2148_) + (_e2089_.member_3_ * _e2152_)) + _e2089_.member_5_));
                                                                phi_4604_ = type_19_(_e2132_, _e2136_, _e2140_, _e2144_, _e2148_, _e2152_);
                                                            } else {
                                                                phi_4603_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                phi_4604_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2182_ = phi_4603_;
                                                            let _e2184_ = phi_4604_;
                                                            workgroupBarrier();
                                                            if _e1422_ {
                                                                let _e2185_ = (_e1420_ & 127u);
                                                                if (_e2185_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2185_] = _e2182_.member;
                                                                let _e2190_ = (128u + _e2185_);
                                                                if (_e2190_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2190_] = _e2182_.member_1_;
                                                                let _e2194_ = (256u + _e2185_);
                                                                if (_e2194_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2194_] = _e2182_.member_2_;
                                                                let _e2198_ = (384u + _e2185_);
                                                                if (_e2198_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2198_] = _e2182_.member_3_;
                                                                let _e2202_ = (512u + _e2185_);
                                                                if (_e2202_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2202_] = _e2182_.member_4_;
                                                                let _e2206_ = (640u + _e2185_);
                                                                if (_e2206_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2206_] = _e2182_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e1527_ {
                                                                let _e2209_ = (_e1418_ & 127u);
                                                                if (_e2209_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2212_ = scan_scratch[_e2209_];
                                                                let _e2213_ = (128u + _e2209_);
                                                                if (_e2213_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2216_ = scan_scratch[_e2213_];
                                                                let _e2217_ = (256u + _e2209_);
                                                                if (_e2217_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2220_ = scan_scratch[_e2217_];
                                                                let _e2221_ = (384u + _e2209_);
                                                                if (_e2221_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2224_ = scan_scratch[_e2221_];
                                                                let _e2225_ = (512u + _e2209_);
                                                                if (_e2225_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2228_ = scan_scratch[_e2225_];
                                                                let _e2229_ = (640u + _e2209_);
                                                                if (_e2229_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2232_ = scan_scratch[_e2229_];
                                                                phi_4710_ = type_19_(_e2212_, _e2216_, _e2220_, _e2224_, _e2228_, _e2232_);
                                                            } else {
                                                                phi_4710_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2235_ = phi_4710_;
                                                            phi_4712_ = 1u;
                                                            phi_4715_ = _e2235_;
                                                            loop {
                                                                let _e2237_ = phi_4712_;
                                                                let _e2239_ = phi_4715_;
                                                                let _e2240_ = (_e2237_ < 128u);
                                                                if _e2240_ {
                                                                    if _e1527_ {
                                                                        let _e2241_ = (_e1418_ >= _e2237_);
                                                                        if _e2241_ {
                                                                            let _e2243_ = ((_e1418_ - _e2237_) & 127u);
                                                                            if (_e2243_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2246_ = scan_scratch[_e2243_];
                                                                            let _e2247_ = (128u + _e2243_);
                                                                            if (_e2247_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2250_ = scan_scratch[_e2247_];
                                                                            let _e2251_ = (256u + _e2243_);
                                                                            if (_e2251_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2254_ = scan_scratch[_e2251_];
                                                                            let _e2255_ = (384u + _e2243_);
                                                                            if (_e2255_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2258_ = scan_scratch[_e2255_];
                                                                            let _e2259_ = (512u + _e2243_);
                                                                            if (_e2259_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2262_ = scan_scratch[_e2259_];
                                                                            let _e2263_ = (640u + _e2243_);
                                                                            if (_e2263_ < 1024u) {
                                                                            } else {
                                                                                phi_8157_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2266_ = scan_scratch[_e2263_];
                                                                            phi_4815_ = type_19_(((_e2239_.member * _e2246_) + (_e2239_.member_1_ * _e2254_)), ((_e2239_.member * _e2250_) + (_e2239_.member_1_ * _e2258_)), ((_e2239_.member_2_ * _e2246_) + (_e2239_.member_3_ * _e2254_)), ((_e2239_.member_2_ * _e2250_) + (_e2239_.member_3_ * _e2258_)), (((_e2239_.member * _e2262_) + (_e2239_.member_1_ * _e2266_)) + _e2239_.member_4_), (((_e2239_.member_2_ * _e2262_) + (_e2239_.member_3_ * _e2266_)) + _e2239_.member_5_));
                                                                        } else {
                                                                            phi_4815_ = type_19_();
                                                                        }
                                                                        let _e2295_ = phi_4815_;
                                                                        phi_4817_ = _e2295_;
                                                                        phi_4818_ = select(true, false, _e2241_);
                                                                    } else {
                                                                        phi_4817_ = type_19_();
                                                                        phi_4818_ = true;
                                                                    }
                                                                    let _e2298_ = phi_4817_;
                                                                    let _e2300_ = phi_4818_;
                                                                    if _e2300_ {
                                                                        phi_4822_ = _e2239_;
                                                                    } else {
                                                                        phi_4822_ = _e2298_;
                                                                    }
                                                                    let _e2302_ = phi_4822_;
                                                                    workgroupBarrier();
                                                                    if _e1527_ {
                                                                        let _e2303_ = (_e1418_ & 127u);
                                                                        if (_e2303_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2303_] = _e2302_.member;
                                                                        let _e2308_ = (128u + _e2303_);
                                                                        if (_e2308_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2308_] = _e2302_.member_1_;
                                                                        let _e2312_ = (256u + _e2303_);
                                                                        if (_e2312_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2312_] = _e2302_.member_2_;
                                                                        let _e2316_ = (384u + _e2303_);
                                                                        if (_e2316_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2316_] = _e2302_.member_3_;
                                                                        let _e2320_ = (512u + _e2303_);
                                                                        if (_e2320_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2320_] = _e2302_.member_4_;
                                                                        let _e2324_ = (640u + _e2303_);
                                                                        if (_e2324_ < 1024u) {
                                                                        } else {
                                                                            phi_8157_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2324_] = _e2302_.member_5_;
                                                                        phi_4875_ = _e2302_;
                                                                    } else {
                                                                        phi_4875_ = _e2239_;
                                                                    }
                                                                    let _e2328_ = phi_4875_;
                                                                    workgroupBarrier();
                                                                    phi_4713_ = (_e2237_ << bitcast<u32>(1i));
                                                                    phi_4716_ = _e2328_;
                                                                } else {
                                                                    phi_4713_ = u32();
                                                                    phi_4716_ = type_19_();
                                                                }
                                                                let _e2332_ = phi_4713_;
                                                                let _e2334_ = phi_4716_;
                                                                phi_4712_ = _e2332_;
                                                                phi_4715_ = _e2334_;
                                                                phi_8157_ = _e1656_;
                                                                if !(_e2240_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e2337_ = phi_8157_;
                                                            phi_8317_ = _e2337_;
                                                            if _e2337_ {
                                                                break;
                                                            }
                                                            if _e1657_ {
                                                                phi_4939_ = array<f32, 2>(_e2096_, _e2103_);
                                                            } else {
                                                                let _e2339_ = ((_e1420_ - 1u) & 127u);
                                                                if (_e2339_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2342_ = scan_scratch[_e2339_];
                                                                let _e2343_ = (128u + _e2339_);
                                                                if (_e2343_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2346_ = scan_scratch[_e2343_];
                                                                let _e2347_ = (256u + _e2339_);
                                                                if (_e2347_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2350_ = scan_scratch[_e2347_];
                                                                let _e2351_ = (384u + _e2339_);
                                                                if (_e2351_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2354_ = scan_scratch[_e2351_];
                                                                let _e2355_ = (512u + _e2339_);
                                                                if (_e2355_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2358_ = scan_scratch[_e2355_];
                                                                let _e2359_ = (640u + _e2339_);
                                                                if (_e2359_ < 1024u) {
                                                                } else {
                                                                    phi_8317_ = true;
                                                                    break;
                                                                }
                                                                let _e2362_ = scan_scratch[_e2359_];
                                                                phi_4939_ = array<f32, 2>((((_e2342_ * _e2096_) + (_e2346_ * _e2103_)) + _e2358_), (((_e2350_ * _e2096_) + (_e2354_ * _e2103_)) + _e2362_));
                                                            }
                                                            let _e2373_ = phi_4939_;
                                                            if _e1422_ {
                                                                phi_4962_ = array<f32, 2>((((_e2184_.member * _e2373_[0]) + (_e2184_.member_1_ * _e2373_[1])) + _e2184_.member_4_), (((_e2184_.member_2_ * _e2373_[0]) + (_e2184_.member_3_ * _e2373_[1])) + _e2184_.member_5_));
                                                            } else {
                                                                phi_4962_ = _e2373_;
                                                            }
                                                            let _e2392_ = phi_4962_;
                                                            workgroupBarrier();
                                                            if _e1713_ {
                                                                phi_4973_ = 0u;
                                                            } else {
                                                                if (_e336_ <= 256u) {
                                                                    phi_4972_ = (_e336_ - 1u);
                                                                } else {
                                                                    phi_4972_ = 255u;
                                                                }
                                                                let _e2396_ = phi_4972_;
                                                                phi_4973_ = _e2396_;
                                                            }
                                                            let _e2398_ = phi_4973_;
                                                            if _e1713_ {
                                                                if (_e1418_ == 0u) {
                                                                    scan_scratch[0] = _e2096_;
                                                                    scan_scratch[1] = _e2103_;
                                                                }
                                                            } else {
                                                                if (_e1418_ == _e2398_) {
                                                                    let _e2416_ = bitcast<u32>((((_e2089_.member * _e2392_[0]) + (_e2089_.member_1_ * _e2392_[1])) + _e2089_.member_4_));
                                                                    let _e2417_ = (_e2416_ & 2139095040u);
                                                                    if (_e2417_ == 2139095040u) {
                                                                        phi_5016_ = true;
                                                                    } else {
                                                                        phi_5016_ = (_e2417_ == 0u);
                                                                    }
                                                                    let _e2421_ = phi_5016_;
                                                                    scan_scratch[0] = bitcast<f32>(select(_e2416_, 0u, _e2421_));
                                                                    let _e2424_ = bitcast<u32>((((_e2089_.member_2_ * _e2392_[0]) + (_e2089_.member_3_ * _e2392_[1])) + _e2089_.member_5_));
                                                                    let _e2425_ = (_e2424_ & 2139095040u);
                                                                    if (_e2425_ == 2139095040u) {
                                                                        phi_5033_ = true;
                                                                    } else {
                                                                        phi_5033_ = (_e2425_ == 0u);
                                                                    }
                                                                    let _e2429_ = phi_5033_;
                                                                    scan_scratch[1] = bitcast<f32>(select(_e2424_, 0u, _e2429_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            let _e2433_ = scan_scratch[0];
                                                            let _e2434_ = scan_scratch[1];
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_5054_ = vec4<f32>(_e2433_, _e1008_.y, _e1008_.z, _e1008_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5054_ = vec4<f32>(_e1008_.x, _e2433_, _e1008_.z, _e1008_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5054_ = vec4<f32>(_e1008_.x, _e1008_.y, _e2433_, _e1008_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5054_ = vec4<f32>(_e1008_.x, _e1008_.y, _e1008_.z, _e2433_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2457_ = phi_5054_;
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_5065_ = vec4<f32>(_e2434_, _e1006_.y, _e1006_.z, _e1006_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5065_ = vec4<f32>(_e1006_.x, _e2434_, _e1006_.z, _e1006_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5065_ = vec4<f32>(_e1006_.x, _e1006_.y, _e2434_, _e1006_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5065_ = vec4<f32>(_e1006_.x, _e1006_.y, _e1006_.z, _e2434_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2480_ = phi_5065_;
                                                            if _e330_ {
                                                                let _e2482_ = (_e1221_ - _e2392_[1]);
                                                                let _e2486_ = ((_e2076_ * _e2392_[0]) + (_e2077_ * _e2482_));
                                                                let _e2490_ = ((_e2392_[1] + (_e2077_ * _e2392_[0])) + (_e2078_ * _e2482_));
                                                                let _e2494_ = bitcast<u32>(_e2490_);
                                                                let _e2495_ = (_e2494_ & 2139095040u);
                                                                if (_e2495_ == 2139095040u) {
                                                                    phi_5094_ = true;
                                                                } else {
                                                                    phi_5094_ = (_e2495_ == 0u);
                                                                }
                                                                let _e2499_ = phi_5094_;
                                                                let _e2501_ = bitcast<f32>(select(_e2494_, 0u, _e2499_));
                                                                switch bitcast<i32>(_e1028_) {
                                                                    case 0: {
                                                                        phi_5110_ = vec4<f32>(_e2501_, _e1018_.y, _e1018_.z, _e1018_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5110_ = vec4<f32>(_e1018_.x, _e2501_, _e1018_.z, _e1018_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5110_ = vec4<f32>(_e1018_.x, _e1018_.y, _e2501_, _e1018_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5110_ = vec4<f32>(_e1018_.x, _e1018_.y, _e1018_.z, _e2501_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2524_ = phi_5110_;
                                                                let _e2525_ = bitcast<u32>(_e2486_);
                                                                let _e2526_ = (_e2525_ & 2139095040u);
                                                                if (_e2526_ == 2139095040u) {
                                                                    phi_5121_ = true;
                                                                } else {
                                                                    phi_5121_ = (_e2526_ == 0u);
                                                                }
                                                                let _e2530_ = phi_5121_;
                                                                let _e2532_ = bitcast<f32>(select(_e2525_, 0u, _e2530_));
                                                                switch bitcast<i32>(_e1028_) {
                                                                    case 0: {
                                                                        phi_5137_ = vec4<f32>(_e2532_, _e1016_.y, _e1016_.z, _e1016_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5137_ = vec4<f32>(_e1016_.x, _e2532_, _e1016_.z, _e1016_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5137_ = vec4<f32>(_e1016_.x, _e1016_.y, _e2532_, _e1016_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5137_ = vec4<f32>(_e1016_.x, _e1016_.y, _e1016_.z, _e2532_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2555_ = phi_5137_;
                                                                let _e2556_ = bitcast<u32>(((_e1221_ - (_e2062_ * _e2486_)) - _e2490_));
                                                                let _e2557_ = (_e2556_ & 2139095040u);
                                                                if (_e2557_ == 2139095040u) {
                                                                    phi_5148_ = true;
                                                                } else {
                                                                    phi_5148_ = (_e2557_ == 0u);
                                                                }
                                                                let _e2561_ = phi_5148_;
                                                                let _e2563_ = bitcast<f32>(select(_e2556_, 0u, _e2561_));
                                                                switch bitcast<i32>(_e1028_) {
                                                                    case 0: {
                                                                        phi_5164_ = vec4<f32>(_e2563_, _e1014_.y, _e1014_.z, _e1014_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5164_ = vec4<f32>(_e1014_.x, _e2563_, _e1014_.z, _e1014_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5164_ = vec4<f32>(_e1014_.x, _e1014_.y, _e2563_, _e1014_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5164_ = vec4<f32>(_e1014_.x, _e1014_.y, _e1014_.z, _e2563_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2586_ = phi_5164_;
                                                                phi_5165_ = _e2586_;
                                                                phi_5166_ = _e2555_;
                                                                phi_5167_ = _e2524_;
                                                            } else {
                                                                phi_5165_ = _e1014_;
                                                                phi_5166_ = _e1016_;
                                                                phi_5167_ = _e1018_;
                                                            }
                                                            let _e2588_ = phi_5165_;
                                                            let _e2590_ = phi_5166_;
                                                            let _e2592_ = phi_5167_;
                                                            phi_8283_ = _e2337_;
                                                            phi_5168_ = _e2480_;
                                                            phi_5169_ = _e2457_;
                                                            phi_5170_ = _e2588_;
                                                            phi_5171_ = _e2590_;
                                                            phi_5172_ = _e2592_;
                                                        }
                                                        let _e2594_ = phi_8283_;
                                                        let _e2596_ = phi_5168_;
                                                        let _e2598_ = phi_5169_;
                                                        let _e2600_ = phi_5170_;
                                                        let _e2602_ = phi_5171_;
                                                        let _e2604_ = phi_5172_;
                                                        phi_8282_ = _e2594_;
                                                        phi_5173_ = _e2596_;
                                                        phi_5174_ = _e2598_;
                                                        phi_5175_ = _e1807_;
                                                        phi_5176_ = _e1784_;
                                                        phi_5177_ = _e2600_;
                                                        phi_5178_ = _e2602_;
                                                        phi_5179_ = _e2604_;
                                                        phi_5180_ = _e1915_;
                                                        phi_5181_ = _e1917_;
                                                        phi_5182_ = _e1919_;
                                                    }
                                                    let _e2606_ = phi_8282_;
                                                    let _e2608_ = phi_5173_;
                                                    let _e2610_ = phi_5174_;
                                                    let _e2612_ = phi_5175_;
                                                    let _e2614_ = phi_5176_;
                                                    let _e2616_ = phi_5177_;
                                                    let _e2618_ = phi_5178_;
                                                    let _e2620_ = phi_5179_;
                                                    let _e2622_ = phi_5180_;
                                                    let _e2624_ = phi_5181_;
                                                    let _e2626_ = phi_5182_;
                                                    phi_8281_ = _e2606_;
                                                    phi_5183_ = _e2608_;
                                                    phi_5184_ = _e2610_;
                                                    phi_5185_ = _e2612_;
                                                    phi_5186_ = _e2614_;
                                                    phi_5187_ = _e2616_;
                                                    phi_5188_ = _e2618_;
                                                    phi_5189_ = _e2620_;
                                                    phi_5190_ = _e2622_;
                                                    phi_5191_ = _e2624_;
                                                    phi_5192_ = _e2626_;
                                                    phi_5193_ = _e1232_;
                                                } else {
                                                    phi_8281_ = _e1004_;
                                                    phi_5183_ = vec4<f32>();
                                                    phi_5184_ = vec4<f32>();
                                                    phi_5185_ = vec4<f32>();
                                                    phi_5186_ = vec4<f32>();
                                                    phi_5187_ = vec4<f32>();
                                                    phi_5188_ = vec4<f32>();
                                                    phi_5189_ = vec4<f32>();
                                                    phi_5190_ = vec4<f32>();
                                                    phi_5191_ = vec4<f32>();
                                                    phi_5192_ = vec4<f32>();
                                                    phi_5193_ = true;
                                                }
                                                let _e2628_ = phi_8281_;
                                                let _e2630_ = phi_5183_;
                                                let _e2632_ = phi_5184_;
                                                let _e2634_ = phi_5185_;
                                                let _e2636_ = phi_5186_;
                                                let _e2638_ = phi_5187_;
                                                let _e2640_ = phi_5188_;
                                                let _e2642_ = phi_5189_;
                                                let _e2644_ = phi_5190_;
                                                let _e2646_ = phi_5191_;
                                                let _e2648_ = phi_5192_;
                                                let _e2650_ = phi_5193_;
                                                if _e2650_ {
                                                    let _e2653_ = (1f + (_e1059_ * (_e1059_ + _e1090_)));
                                                    let _e2656_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2653_)));
                                                    let _e2660_ = (_e2656_ + (_e2656_ * (1f - (_e2653_ * _e2656_))));
                                                    let _e2664_ = (_e2660_ + (_e2660_ * (1f - (_e2653_ * _e2660_))));
                                                    let _e2665_ = (_e1059_ * _e2664_);
                                                    let _e2666_ = (_e1059_ * _e2665_);
                                                    if _e123_ {
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5226_ = _e1012_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5226_ = _e1012_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5226_ = _e1012_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5226_ = _e1012_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e3261_ = phi_5226_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5237_ = _e1010_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5237_ = _e1010_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5237_ = _e1010_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5237_ = _e1010_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e3268_ = phi_5237_;
                                                        let _e3269_ = array<f32, 2>(_e3261_, _e3268_);
                                                        let _e3270_ = (_e98_ & 255u);
                                                        let _e3271_ = (_e2665_ + _e2665_);
                                                        let _e3272_ = (_e2666_ + _e2666_);
                                                        let _e3274_ = ((_e2664_ + _e2664_) - 1f);
                                                        let _e3275_ = -(_e3271_);
                                                        let _e3276_ = (1f - _e3272_);
                                                        if _e330_ {
                                                            phi_5250_ = (_e3271_ * _e1200_);
                                                        } else {
                                                            phi_5250_ = 0f;
                                                        }
                                                        let _e3279_ = phi_5250_;
                                                        if _e330_ {
                                                            phi_5255_ = (_e3272_ * _e1200_);
                                                        } else {
                                                            phi_5255_ = 0f;
                                                        }
                                                        let _e3282_ = phi_5255_;
                                                        let _e3283_ = (_e3270_ == 0u);
                                                        if _e3283_ {
                                                            if (_e336_ > 0u) {
                                                                phi_5272_ = (_e3282_ + ((_e3271_ * _e3261_) + (_e3276_ * _e3268_)));
                                                                phi_5273_ = (_e3279_ + ((_e3274_ * _e3261_) + (_e3275_ * _e3268_)));
                                                            } else {
                                                                phi_5272_ = _e3282_;
                                                                phi_5273_ = _e3279_;
                                                            }
                                                            let _e3294_ = phi_5272_;
                                                            let _e3296_ = phi_5273_;
                                                            phi_5274_ = _e3294_;
                                                            phi_5275_ = _e3296_;
                                                        } else {
                                                            phi_5274_ = _e3282_;
                                                            phi_5275_ = _e3279_;
                                                        }
                                                        let _e3298_ = phi_5274_;
                                                        let _e3300_ = phi_5275_;
                                                        let _e3301_ = (_e3270_ < 1024u);
                                                        if _e3301_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3270_] = _e3300_;
                                                        let _e3303_ = (256u + _e3270_);
                                                        let _e3304_ = (_e3303_ < 1024u);
                                                        if _e3304_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3303_] = _e3298_;
                                                        workgroupBarrier();
                                                        phi_5290_ = _e3276_;
                                                        phi_5293_ = _e3271_;
                                                        phi_5295_ = _e3275_;
                                                        phi_5297_ = _e3274_;
                                                        phi_5299_ = 1u;
                                                        phi_5301_ = _e3298_;
                                                        phi_5303_ = _e3300_;
                                                        loop {
                                                            let _e3307_ = phi_5290_;
                                                            let _e3309_ = phi_5293_;
                                                            let _e3311_ = phi_5295_;
                                                            let _e3313_ = phi_5297_;
                                                            let _e3315_ = phi_5299_;
                                                            let _e3317_ = phi_5301_;
                                                            let _e3319_ = phi_5303_;
                                                            let _e3320_ = (_e3315_ < 256u);
                                                            if _e3320_ {
                                                                if (_e3270_ >= _e3315_) {
                                                                    let _e3323_ = ((_e3270_ - _e3315_) & 255u);
                                                                    if (_e3323_ < 1024u) {
                                                                    } else {
                                                                        phi_8307_ = true;
                                                                        break;
                                                                    }
                                                                    let _e3326_ = scan_scratch[_e3323_];
                                                                    let _e3327_ = (256u + _e3323_);
                                                                    if (_e3327_ < 1024u) {
                                                                    } else {
                                                                        phi_8307_ = true;
                                                                        break;
                                                                    }
                                                                    let _e3330_ = scan_scratch[_e3327_];
                                                                    phi_5340_ = (((_e3309_ * _e3326_) + (_e3307_ * _e3330_)) + _e3317_);
                                                                    phi_5341_ = (((_e3313_ * _e3326_) + (_e3311_ * _e3330_)) + _e3319_);
                                                                } else {
                                                                    phi_5340_ = _e3317_;
                                                                    phi_5341_ = _e3319_;
                                                                }
                                                                let _e3340_ = phi_5340_;
                                                                let _e3342_ = phi_5341_;
                                                                workgroupBarrier();
                                                                if _e3301_ {
                                                                } else {
                                                                    phi_8307_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e3270_] = _e3342_;
                                                                if _e3304_ {
                                                                } else {
                                                                    phi_8307_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e3303_] = _e3340_;
                                                                let _e3346_ = (_e3313_ + _e3307_);
                                                                workgroupBarrier();
                                                                phi_5291_ = ((_e3309_ * _e3311_) + (_e3307_ * _e3307_));
                                                                phi_5294_ = (_e3309_ * _e3346_);
                                                                phi_5296_ = (_e3311_ * _e3346_);
                                                                phi_5298_ = ((_e3313_ * _e3313_) + (_e3311_ * _e3309_));
                                                                phi_5300_ = (_e3315_ << bitcast<u32>(1i));
                                                                phi_5302_ = _e3340_;
                                                                phi_5304_ = _e3342_;
                                                            } else {
                                                                phi_5291_ = f32();
                                                                phi_5294_ = f32();
                                                                phi_5296_ = f32();
                                                                phi_5298_ = f32();
                                                                phi_5300_ = u32();
                                                                phi_5302_ = f32();
                                                                phi_5304_ = f32();
                                                            }
                                                            let _e3355_ = phi_5291_;
                                                            let _e3357_ = phi_5294_;
                                                            let _e3359_ = phi_5296_;
                                                            let _e3361_ = phi_5298_;
                                                            let _e3363_ = phi_5300_;
                                                            let _e3365_ = phi_5302_;
                                                            let _e3367_ = phi_5304_;
                                                            phi_5290_ = _e3355_;
                                                            phi_5293_ = _e3357_;
                                                            phi_5295_ = _e3359_;
                                                            phi_5297_ = _e3361_;
                                                            phi_5299_ = _e3363_;
                                                            phi_5301_ = _e3365_;
                                                            phi_5303_ = _e3367_;
                                                            phi_8307_ = _e2628_;
                                                            if !(_e3320_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3370_ = phi_8307_;
                                                        phi_8317_ = _e3370_;
                                                        if _e3370_ {
                                                            break;
                                                        }
                                                        if _e3283_ {
                                                            phi_5390_ = _e3269_;
                                                        } else {
                                                            let _e3372_ = ((_e3270_ - 1u) & 255u);
                                                            if (_e3372_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e3375_ = scan_scratch[_e3372_];
                                                            let _e3376_ = (256u + _e3372_);
                                                            if (_e3376_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e3379_ = scan_scratch[_e3376_];
                                                            phi_5390_ = array<f32, 2>(_e3375_, _e3379_);
                                                        }
                                                        let _e3382_ = phi_5390_;
                                                        if (_e336_ > 0u) {
                                                            if (_e336_ <= 256u) {
                                                                phi_5400_ = (_e336_ - 1u);
                                                            } else {
                                                                phi_5400_ = 255u;
                                                            }
                                                            let _e3387_ = phi_5400_;
                                                            if (_e3387_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e3390_ = scan_scratch[_e3387_];
                                                            let _e3391_ = bitcast<u32>(_e3390_);
                                                            let _e3392_ = (_e3391_ & 2139095040u);
                                                            if (_e3392_ == 2139095040u) {
                                                                phi_5418_ = true;
                                                            } else {
                                                                phi_5418_ = (_e3392_ == 0u);
                                                            }
                                                            let _e3396_ = phi_5418_;
                                                            let _e3399_ = (256u + _e3387_);
                                                            if (_e3399_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e3402_ = scan_scratch[_e3399_];
                                                            let _e3403_ = bitcast<u32>(_e3402_);
                                                            let _e3404_ = (_e3403_ & 2139095040u);
                                                            if (_e3404_ == 2139095040u) {
                                                                phi_5442_ = true;
                                                            } else {
                                                                phi_5442_ = (_e3404_ == 0u);
                                                            }
                                                            let _e3408_ = phi_5442_;
                                                            phi_5449_ = array<f32, 2>(bitcast<f32>(select(_e3391_, 0u, _e3396_)), bitcast<f32>(select(_e3403_, 0u, _e3408_)));
                                                        } else {
                                                            phi_5449_ = _e3269_;
                                                        }
                                                        let _e3413_ = phi_5449_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5461_ = vec4<f32>(_e3413_[0], _e1012_.y, _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5461_ = vec4<f32>(_e1012_.x, _e3413_[0], _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5461_ = vec4<f32>(_e1012_.x, _e1012_.y, _e3413_[0], _e1012_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5461_ = vec4<f32>(_e1012_.x, _e1012_.y, _e1012_.z, _e3413_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e3437_ = phi_5461_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5473_ = vec4<f32>(_e3413_[1], _e1010_.y, _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5473_ = vec4<f32>(_e1010_.x, _e3413_[1], _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5473_ = vec4<f32>(_e1010_.x, _e1010_.y, _e3413_[1], _e1010_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5473_ = vec4<f32>(_e1010_.x, _e1010_.y, _e1010_.z, _e3413_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e3461_ = phi_5473_;
                                                        if _e330_ {
                                                            let _e3463_ = (_e1200_ - _e3382_[1]);
                                                            let _e3467_ = ((_e2664_ * _e3382_[0]) + (_e2665_ * _e3463_));
                                                            let _e3471_ = ((_e3382_[1] + (_e2665_ * _e3382_[0])) + (_e2666_ * _e3463_));
                                                            let _e3475_ = bitcast<u32>(_e3471_);
                                                            let _e3476_ = (_e3475_ & 2139095040u);
                                                            if (_e3476_ == 2139095040u) {
                                                                phi_5502_ = true;
                                                            } else {
                                                                phi_5502_ = (_e3476_ == 0u);
                                                            }
                                                            let _e3480_ = phi_5502_;
                                                            let _e3482_ = bitcast<f32>(select(_e3475_, 0u, _e3480_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_5518_ = vec4<f32>(_e3482_, _e1024_.y, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5518_ = vec4<f32>(_e1024_.x, _e3482_, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5518_ = vec4<f32>(_e1024_.x, _e1024_.y, _e3482_, _e1024_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5518_ = vec4<f32>(_e1024_.x, _e1024_.y, _e1024_.z, _e3482_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3505_ = phi_5518_;
                                                            let _e3506_ = bitcast<u32>(_e3467_);
                                                            let _e3507_ = (_e3506_ & 2139095040u);
                                                            if (_e3507_ == 2139095040u) {
                                                                phi_5529_ = true;
                                                            } else {
                                                                phi_5529_ = (_e3507_ == 0u);
                                                            }
                                                            let _e3511_ = phi_5529_;
                                                            let _e3513_ = bitcast<f32>(select(_e3506_, 0u, _e3511_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_5545_ = vec4<f32>(_e3513_, _e1022_.y, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5545_ = vec4<f32>(_e1022_.x, _e3513_, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5545_ = vec4<f32>(_e1022_.x, _e1022_.y, _e3513_, _e1022_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5545_ = vec4<f32>(_e1022_.x, _e1022_.y, _e1022_.z, _e3513_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3536_ = phi_5545_;
                                                            let _e3537_ = bitcast<u32>(((_e1200_ - (_e1090_ * _e3467_)) - _e3471_));
                                                            let _e3538_ = (_e3537_ & 2139095040u);
                                                            if (_e3538_ == 2139095040u) {
                                                                phi_5556_ = true;
                                                            } else {
                                                                phi_5556_ = (_e3538_ == 0u);
                                                            }
                                                            let _e3542_ = phi_5556_;
                                                            let _e3544_ = bitcast<f32>(select(_e3537_, 0u, _e3542_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_5572_ = vec4<f32>(_e3544_, _e1020_.y, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5572_ = vec4<f32>(_e1020_.x, _e3544_, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5572_ = vec4<f32>(_e1020_.x, _e1020_.y, _e3544_, _e1020_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5572_ = vec4<f32>(_e1020_.x, _e1020_.y, _e1020_.z, _e3544_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3567_ = phi_5572_;
                                                            phi_5573_ = _e3567_;
                                                            phi_5574_ = _e3536_;
                                                            phi_5575_ = _e3505_;
                                                        } else {
                                                            phi_5573_ = _e1020_;
                                                            phi_5574_ = _e1022_;
                                                            phi_5575_ = _e1024_;
                                                        }
                                                        let _e3569_ = phi_5573_;
                                                        let _e3571_ = phi_5574_;
                                                        let _e3573_ = phi_5575_;
                                                        phi_8320_ = _e3370_;
                                                        phi_6230_ = _e1006_;
                                                        phi_6231_ = _e1008_;
                                                        phi_6232_ = _e3461_;
                                                        phi_6233_ = _e3437_;
                                                        phi_6234_ = _e1014_;
                                                        phi_6235_ = _e1016_;
                                                        phi_6236_ = _e1018_;
                                                        phi_6237_ = _e3569_;
                                                        phi_6238_ = _e3571_;
                                                        phi_6239_ = _e3573_;
                                                    } else {
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5586_ = _e1012_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5586_ = _e1012_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5586_ = _e1012_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5586_ = _e1012_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e2673_ = phi_5586_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5597_ = _e1010_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5597_ = _e1010_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5597_ = _e1010_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5597_ = _e1010_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e2680_ = phi_5597_;
                                                        let _e2681_ = array<f32, 2>(_e2673_, _e2680_);
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5609_ = _e1008_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5609_ = _e1008_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5609_ = _e1008_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5609_ = _e1008_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e2688_ = phi_5609_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5620_ = _e1006_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5620_ = _e1006_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5620_ = _e1006_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5620_ = _e1006_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e2695_ = phi_5620_;
                                                        let _e2696_ = array<f32, 2>(_e2688_, _e2695_);
                                                        let _e2697_ = (_e98_ & 255u);
                                                        let _e2698_ = (_e2665_ + _e2665_);
                                                        let _e2699_ = (_e2666_ + _e2666_);
                                                        let _e2701_ = ((_e2664_ + _e2664_) - 1f);
                                                        let _e2702_ = -(_e2698_);
                                                        let _e2703_ = (1f - _e2699_);
                                                        if _e330_ {
                                                            phi_5633_ = (_e2698_ * _e1200_);
                                                        } else {
                                                            phi_5633_ = 0f;
                                                        }
                                                        let _e2706_ = phi_5633_;
                                                        if _e330_ {
                                                            phi_5638_ = (_e2699_ * _e1200_);
                                                        } else {
                                                            phi_5638_ = 0f;
                                                        }
                                                        let _e2709_ = phi_5638_;
                                                        if _e330_ {
                                                            phi_5643_ = (_e2698_ * _e1221_);
                                                        } else {
                                                            phi_5643_ = 0f;
                                                        }
                                                        let _e2712_ = phi_5643_;
                                                        if _e330_ {
                                                            phi_5648_ = (_e2699_ * _e1221_);
                                                        } else {
                                                            phi_5648_ = 0f;
                                                        }
                                                        let _e2715_ = phi_5648_;
                                                        let _e2716_ = (_e2697_ == 0u);
                                                        if _e2716_ {
                                                            if (_e336_ > 0u) {
                                                                phi_5673_ = (_e2715_ + ((_e2698_ * _e2688_) + (_e2703_ * _e2695_)));
                                                                phi_5674_ = (_e2712_ + ((_e2701_ * _e2688_) + (_e2702_ * _e2695_)));
                                                                phi_5675_ = (_e2709_ + ((_e2698_ * _e2673_) + (_e2703_ * _e2680_)));
                                                                phi_5676_ = (_e2706_ + ((_e2701_ * _e2673_) + (_e2702_ * _e2680_)));
                                                            } else {
                                                                phi_5673_ = _e2715_;
                                                                phi_5674_ = _e2712_;
                                                                phi_5675_ = _e2709_;
                                                                phi_5676_ = _e2706_;
                                                            }
                                                            let _e2735_ = phi_5673_;
                                                            let _e2737_ = phi_5674_;
                                                            let _e2739_ = phi_5675_;
                                                            let _e2741_ = phi_5676_;
                                                            phi_5677_ = _e2735_;
                                                            phi_5678_ = _e2737_;
                                                            phi_5679_ = _e2739_;
                                                            phi_5680_ = _e2741_;
                                                        } else {
                                                            phi_5677_ = _e2715_;
                                                            phi_5678_ = _e2712_;
                                                            phi_5679_ = _e2709_;
                                                            phi_5680_ = _e2706_;
                                                        }
                                                        let _e2743_ = phi_5677_;
                                                        let _e2745_ = phi_5678_;
                                                        let _e2747_ = phi_5679_;
                                                        let _e2749_ = phi_5680_;
                                                        let _e2750_ = (_e2697_ < 1024u);
                                                        if _e2750_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2697_] = _e2749_;
                                                        let _e2752_ = (256u + _e2697_);
                                                        let _e2753_ = (_e2752_ < 1024u);
                                                        if _e2753_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2752_] = _e2747_;
                                                        let _e2755_ = (512u + _e2697_);
                                                        let _e2756_ = (_e2755_ < 1024u);
                                                        if _e2756_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2755_] = _e2745_;
                                                        let _e2758_ = (768u + _e2697_);
                                                        let _e2759_ = (_e2758_ < 1024u);
                                                        if _e2759_ {
                                                        } else {
                                                            phi_8317_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2758_] = _e2743_;
                                                        workgroupBarrier();
                                                        phi_5709_ = _e2703_;
                                                        phi_5712_ = _e2698_;
                                                        phi_5714_ = _e2702_;
                                                        phi_5716_ = _e2701_;
                                                        phi_5718_ = 1u;
                                                        phi_5720_ = _e2743_;
                                                        phi_5722_ = _e2745_;
                                                        phi_5724_ = _e2747_;
                                                        phi_5726_ = _e2749_;
                                                        loop {
                                                            let _e2762_ = phi_5709_;
                                                            let _e2764_ = phi_5712_;
                                                            let _e2766_ = phi_5714_;
                                                            let _e2768_ = phi_5716_;
                                                            let _e2770_ = phi_5718_;
                                                            let _e2772_ = phi_5720_;
                                                            let _e2774_ = phi_5722_;
                                                            let _e2776_ = phi_5724_;
                                                            let _e2778_ = phi_5726_;
                                                            let _e2779_ = (_e2770_ < 256u);
                                                            if _e2779_ {
                                                                if (_e2697_ >= _e2770_) {
                                                                    let _e2782_ = ((_e2697_ - _e2770_) & 255u);
                                                                    if (_e2782_ < 1024u) {
                                                                    } else {
                                                                        phi_8267_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2785_ = scan_scratch[_e2782_];
                                                                    let _e2786_ = (256u + _e2782_);
                                                                    if (_e2786_ < 1024u) {
                                                                    } else {
                                                                        phi_8267_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2789_ = scan_scratch[_e2786_];
                                                                    let _e2790_ = (512u + _e2782_);
                                                                    if (_e2790_ < 1024u) {
                                                                    } else {
                                                                        phi_8267_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2793_ = scan_scratch[_e2790_];
                                                                    let _e2794_ = (768u + _e2782_);
                                                                    if (_e2794_ < 1024u) {
                                                                    } else {
                                                                        phi_8267_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2797_ = scan_scratch[_e2794_];
                                                                    phi_5787_ = (((_e2764_ * _e2793_) + (_e2762_ * _e2797_)) + _e2772_);
                                                                    phi_5788_ = (((_e2768_ * _e2793_) + (_e2766_ * _e2797_)) + _e2774_);
                                                                    phi_5789_ = (((_e2764_ * _e2785_) + (_e2762_ * _e2789_)) + _e2776_);
                                                                    phi_5790_ = (((_e2768_ * _e2785_) + (_e2766_ * _e2789_)) + _e2778_);
                                                                } else {
                                                                    phi_5787_ = _e2772_;
                                                                    phi_5788_ = _e2774_;
                                                                    phi_5789_ = _e2776_;
                                                                    phi_5790_ = _e2778_;
                                                                }
                                                                let _e2815_ = phi_5787_;
                                                                let _e2817_ = phi_5788_;
                                                                let _e2819_ = phi_5789_;
                                                                let _e2821_ = phi_5790_;
                                                                workgroupBarrier();
                                                                if _e2750_ {
                                                                } else {
                                                                    phi_8267_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2697_] = _e2821_;
                                                                if _e2753_ {
                                                                } else {
                                                                    phi_8267_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2752_] = _e2819_;
                                                                if _e2756_ {
                                                                } else {
                                                                    phi_8267_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2755_] = _e2817_;
                                                                if _e2759_ {
                                                                } else {
                                                                    phi_8267_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2758_] = _e2815_;
                                                                let _e2825_ = (_e2768_ + _e2762_);
                                                                workgroupBarrier();
                                                                phi_5710_ = ((_e2764_ * _e2766_) + (_e2762_ * _e2762_));
                                                                phi_5713_ = (_e2764_ * _e2825_);
                                                                phi_5715_ = (_e2766_ * _e2825_);
                                                                phi_5717_ = ((_e2768_ * _e2768_) + (_e2766_ * _e2764_));
                                                                phi_5719_ = (_e2770_ << bitcast<u32>(1i));
                                                                phi_5721_ = _e2815_;
                                                                phi_5723_ = _e2817_;
                                                                phi_5725_ = _e2819_;
                                                                phi_5727_ = _e2821_;
                                                            } else {
                                                                phi_5710_ = f32();
                                                                phi_5713_ = f32();
                                                                phi_5715_ = f32();
                                                                phi_5717_ = f32();
                                                                phi_5719_ = u32();
                                                                phi_5721_ = f32();
                                                                phi_5723_ = f32();
                                                                phi_5725_ = f32();
                                                                phi_5727_ = f32();
                                                            }
                                                            let _e2834_ = phi_5710_;
                                                            let _e2836_ = phi_5713_;
                                                            let _e2838_ = phi_5715_;
                                                            let _e2840_ = phi_5717_;
                                                            let _e2842_ = phi_5719_;
                                                            let _e2844_ = phi_5721_;
                                                            let _e2846_ = phi_5723_;
                                                            let _e2848_ = phi_5725_;
                                                            let _e2850_ = phi_5727_;
                                                            phi_5709_ = _e2834_;
                                                            phi_5712_ = _e2836_;
                                                            phi_5714_ = _e2838_;
                                                            phi_5716_ = _e2840_;
                                                            phi_5718_ = _e2842_;
                                                            phi_5720_ = _e2844_;
                                                            phi_5722_ = _e2846_;
                                                            phi_5724_ = _e2848_;
                                                            phi_5726_ = _e2850_;
                                                            phi_8267_ = _e2628_;
                                                            if !(_e2779_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2853_ = phi_8267_;
                                                        phi_8317_ = _e2853_;
                                                        if _e2853_ {
                                                            break;
                                                        }
                                                        if _e2716_ {
                                                            phi_5870_ = _e2696_;
                                                            phi_5871_ = _e2681_;
                                                        } else {
                                                            let _e2855_ = ((_e2697_ - 1u) & 255u);
                                                            if (_e2855_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2858_ = scan_scratch[_e2855_];
                                                            let _e2859_ = (256u + _e2855_);
                                                            if (_e2859_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2862_ = scan_scratch[_e2859_];
                                                            let _e2864_ = (512u + _e2855_);
                                                            if (_e2864_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2867_ = scan_scratch[_e2864_];
                                                            let _e2868_ = (768u + _e2855_);
                                                            if (_e2868_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2871_ = scan_scratch[_e2868_];
                                                            phi_5870_ = array<f32, 2>(_e2867_, _e2871_);
                                                            phi_5871_ = array<f32, 2>(_e2858_, _e2862_);
                                                        }
                                                        let _e2874_ = phi_5870_;
                                                        let _e2876_ = phi_5871_;
                                                        if (_e336_ > 0u) {
                                                            if (_e336_ <= 256u) {
                                                                phi_5881_ = (_e336_ - 1u);
                                                            } else {
                                                                phi_5881_ = 255u;
                                                            }
                                                            let _e2881_ = phi_5881_;
                                                            if (_e2881_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2884_ = scan_scratch[_e2881_];
                                                            let _e2885_ = bitcast<u32>(_e2884_);
                                                            let _e2886_ = (_e2885_ & 2139095040u);
                                                            if (_e2886_ == 2139095040u) {
                                                                phi_5899_ = true;
                                                            } else {
                                                                phi_5899_ = (_e2886_ == 0u);
                                                            }
                                                            let _e2890_ = phi_5899_;
                                                            let _e2893_ = (256u + _e2881_);
                                                            if (_e2893_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2896_ = scan_scratch[_e2893_];
                                                            let _e2897_ = bitcast<u32>(_e2896_);
                                                            let _e2898_ = (_e2897_ & 2139095040u);
                                                            if (_e2898_ == 2139095040u) {
                                                                phi_5923_ = true;
                                                            } else {
                                                                phi_5923_ = (_e2898_ == 0u);
                                                            }
                                                            let _e2902_ = phi_5923_;
                                                            let _e2906_ = (512u + _e2881_);
                                                            if (_e2906_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2909_ = scan_scratch[_e2906_];
                                                            let _e2910_ = bitcast<u32>(_e2909_);
                                                            let _e2911_ = (_e2910_ & 2139095040u);
                                                            if (_e2911_ == 2139095040u) {
                                                                phi_5948_ = true;
                                                            } else {
                                                                phi_5948_ = (_e2911_ == 0u);
                                                            }
                                                            let _e2915_ = phi_5948_;
                                                            let _e2918_ = (768u + _e2881_);
                                                            if (_e2918_ < 1024u) {
                                                            } else {
                                                                phi_8317_ = true;
                                                                break;
                                                            }
                                                            let _e2921_ = scan_scratch[_e2918_];
                                                            let _e2922_ = bitcast<u32>(_e2921_);
                                                            let _e2923_ = (_e2922_ & 2139095040u);
                                                            if (_e2923_ == 2139095040u) {
                                                                phi_5972_ = true;
                                                            } else {
                                                                phi_5972_ = (_e2923_ == 0u);
                                                            }
                                                            let _e2927_ = phi_5972_;
                                                            phi_5979_ = array<f32, 2>(bitcast<f32>(select(_e2910_, 0u, _e2915_)), bitcast<f32>(select(_e2922_, 0u, _e2927_)));
                                                            phi_5980_ = array<f32, 2>(bitcast<f32>(select(_e2885_, 0u, _e2890_)), bitcast<f32>(select(_e2897_, 0u, _e2902_)));
                                                        } else {
                                                            phi_5979_ = _e2696_;
                                                            phi_5980_ = _e2681_;
                                                        }
                                                        let _e2932_ = phi_5979_;
                                                        let _e2934_ = phi_5980_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_5992_ = vec4<f32>(_e2934_[0], _e1012_.y, _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5992_ = vec4<f32>(_e1012_.x, _e2934_[0], _e1012_.z, _e1012_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5992_ = vec4<f32>(_e1012_.x, _e1012_.y, _e2934_[0], _e1012_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5992_ = vec4<f32>(_e1012_.x, _e1012_.y, _e1012_.z, _e2934_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2958_ = phi_5992_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_6004_ = vec4<f32>(_e2934_[1], _e1010_.y, _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6004_ = vec4<f32>(_e1010_.x, _e2934_[1], _e1010_.z, _e1010_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6004_ = vec4<f32>(_e1010_.x, _e1010_.y, _e2934_[1], _e1010_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6004_ = vec4<f32>(_e1010_.x, _e1010_.y, _e1010_.z, _e2934_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2982_ = phi_6004_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_6016_ = vec4<f32>(_e2932_[0], _e1008_.y, _e1008_.z, _e1008_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6016_ = vec4<f32>(_e1008_.x, _e2932_[0], _e1008_.z, _e1008_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6016_ = vec4<f32>(_e1008_.x, _e1008_.y, _e2932_[0], _e1008_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6016_ = vec4<f32>(_e1008_.x, _e1008_.y, _e1008_.z, _e2932_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e3006_ = phi_6016_;
                                                        switch bitcast<i32>(_e1028_) {
                                                            case 0: {
                                                                phi_6028_ = vec4<f32>(_e2932_[1], _e1006_.y, _e1006_.z, _e1006_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6028_ = vec4<f32>(_e1006_.x, _e2932_[1], _e1006_.z, _e1006_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6028_ = vec4<f32>(_e1006_.x, _e1006_.y, _e2932_[1], _e1006_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6028_ = vec4<f32>(_e1006_.x, _e1006_.y, _e1006_.z, _e2932_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e3030_ = phi_6028_;
                                                        if _e330_ {
                                                            let _e3032_ = (_e1200_ - _e2876_[1]);
                                                            let _e3036_ = ((_e2664_ * _e2876_[0]) + (_e2665_ * _e3032_));
                                                            let _e3040_ = ((_e2876_[1] + (_e2665_ * _e2876_[0])) + (_e2666_ * _e3032_));
                                                            let _e3044_ = bitcast<u32>(_e3040_);
                                                            let _e3045_ = (_e3044_ & 2139095040u);
                                                            if (_e3045_ == 2139095040u) {
                                                                phi_6057_ = true;
                                                            } else {
                                                                phi_6057_ = (_e3045_ == 0u);
                                                            }
                                                            let _e3049_ = phi_6057_;
                                                            let _e3051_ = bitcast<f32>(select(_e3044_, 0u, _e3049_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6073_ = vec4<f32>(_e3051_, _e1024_.y, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6073_ = vec4<f32>(_e1024_.x, _e3051_, _e1024_.z, _e1024_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6073_ = vec4<f32>(_e1024_.x, _e1024_.y, _e3051_, _e1024_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6073_ = vec4<f32>(_e1024_.x, _e1024_.y, _e1024_.z, _e3051_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3074_ = phi_6073_;
                                                            let _e3075_ = bitcast<u32>(_e3036_);
                                                            let _e3076_ = (_e3075_ & 2139095040u);
                                                            if (_e3076_ == 2139095040u) {
                                                                phi_6084_ = true;
                                                            } else {
                                                                phi_6084_ = (_e3076_ == 0u);
                                                            }
                                                            let _e3080_ = phi_6084_;
                                                            let _e3082_ = bitcast<f32>(select(_e3075_, 0u, _e3080_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6100_ = vec4<f32>(_e3082_, _e1022_.y, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6100_ = vec4<f32>(_e1022_.x, _e3082_, _e1022_.z, _e1022_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6100_ = vec4<f32>(_e1022_.x, _e1022_.y, _e3082_, _e1022_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6100_ = vec4<f32>(_e1022_.x, _e1022_.y, _e1022_.z, _e3082_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3105_ = phi_6100_;
                                                            let _e3106_ = bitcast<u32>(((_e1200_ - (_e1090_ * _e3036_)) - _e3040_));
                                                            let _e3107_ = (_e3106_ & 2139095040u);
                                                            if (_e3107_ == 2139095040u) {
                                                                phi_6111_ = true;
                                                            } else {
                                                                phi_6111_ = (_e3107_ == 0u);
                                                            }
                                                            let _e3111_ = phi_6111_;
                                                            let _e3113_ = bitcast<f32>(select(_e3106_, 0u, _e3111_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6127_ = vec4<f32>(_e3113_, _e1020_.y, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6127_ = vec4<f32>(_e1020_.x, _e3113_, _e1020_.z, _e1020_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6127_ = vec4<f32>(_e1020_.x, _e1020_.y, _e3113_, _e1020_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6127_ = vec4<f32>(_e1020_.x, _e1020_.y, _e1020_.z, _e3113_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3136_ = phi_6127_;
                                                            let _e3138_ = (_e1221_ - _e2874_[1]);
                                                            let _e3142_ = ((_e2664_ * _e2874_[0]) + (_e2665_ * _e3138_));
                                                            let _e3146_ = ((_e2874_[1] + (_e2665_ * _e2874_[0])) + (_e2666_ * _e3138_));
                                                            let _e3150_ = bitcast<u32>(_e3146_);
                                                            let _e3151_ = (_e3150_ & 2139095040u);
                                                            if (_e3151_ == 2139095040u) {
                                                                phi_6153_ = true;
                                                            } else {
                                                                phi_6153_ = (_e3151_ == 0u);
                                                            }
                                                            let _e3155_ = phi_6153_;
                                                            let _e3157_ = bitcast<f32>(select(_e3150_, 0u, _e3155_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6169_ = vec4<f32>(_e3157_, _e1018_.y, _e1018_.z, _e1018_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6169_ = vec4<f32>(_e1018_.x, _e3157_, _e1018_.z, _e1018_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6169_ = vec4<f32>(_e1018_.x, _e1018_.y, _e3157_, _e1018_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6169_ = vec4<f32>(_e1018_.x, _e1018_.y, _e1018_.z, _e3157_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3180_ = phi_6169_;
                                                            let _e3181_ = bitcast<u32>(_e3142_);
                                                            let _e3182_ = (_e3181_ & 2139095040u);
                                                            if (_e3182_ == 2139095040u) {
                                                                phi_6180_ = true;
                                                            } else {
                                                                phi_6180_ = (_e3182_ == 0u);
                                                            }
                                                            let _e3186_ = phi_6180_;
                                                            let _e3188_ = bitcast<f32>(select(_e3181_, 0u, _e3186_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6196_ = vec4<f32>(_e3188_, _e1016_.y, _e1016_.z, _e1016_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6196_ = vec4<f32>(_e1016_.x, _e3188_, _e1016_.z, _e1016_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6196_ = vec4<f32>(_e1016_.x, _e1016_.y, _e3188_, _e1016_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6196_ = vec4<f32>(_e1016_.x, _e1016_.y, _e1016_.z, _e3188_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3211_ = phi_6196_;
                                                            let _e3212_ = bitcast<u32>(((_e1221_ - (_e1090_ * _e3142_)) - _e3146_));
                                                            let _e3213_ = (_e3212_ & 2139095040u);
                                                            if (_e3213_ == 2139095040u) {
                                                                phi_6207_ = true;
                                                            } else {
                                                                phi_6207_ = (_e3213_ == 0u);
                                                            }
                                                            let _e3217_ = phi_6207_;
                                                            let _e3219_ = bitcast<f32>(select(_e3212_, 0u, _e3217_));
                                                            switch bitcast<i32>(_e1028_) {
                                                                case 0: {
                                                                    phi_6223_ = vec4<f32>(_e3219_, _e1014_.y, _e1014_.z, _e1014_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6223_ = vec4<f32>(_e1014_.x, _e3219_, _e1014_.z, _e1014_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6223_ = vec4<f32>(_e1014_.x, _e1014_.y, _e3219_, _e1014_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6223_ = vec4<f32>(_e1014_.x, _e1014_.y, _e1014_.z, _e3219_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3242_ = phi_6223_;
                                                            phi_6224_ = _e3242_;
                                                            phi_6225_ = _e3211_;
                                                            phi_6226_ = _e3180_;
                                                            phi_6227_ = _e3136_;
                                                            phi_6228_ = _e3105_;
                                                            phi_6229_ = _e3074_;
                                                        } else {
                                                            phi_6224_ = _e1014_;
                                                            phi_6225_ = _e1016_;
                                                            phi_6226_ = _e1018_;
                                                            phi_6227_ = _e1020_;
                                                            phi_6228_ = _e1022_;
                                                            phi_6229_ = _e1024_;
                                                        }
                                                        let _e3244_ = phi_6224_;
                                                        let _e3246_ = phi_6225_;
                                                        let _e3248_ = phi_6226_;
                                                        let _e3250_ = phi_6227_;
                                                        let _e3252_ = phi_6228_;
                                                        let _e3254_ = phi_6229_;
                                                        phi_8320_ = _e2853_;
                                                        phi_6230_ = _e3030_;
                                                        phi_6231_ = _e3006_;
                                                        phi_6232_ = _e2982_;
                                                        phi_6233_ = _e2958_;
                                                        phi_6234_ = _e3244_;
                                                        phi_6235_ = _e3246_;
                                                        phi_6236_ = _e3248_;
                                                        phi_6237_ = _e3250_;
                                                        phi_6238_ = _e3252_;
                                                        phi_6239_ = _e3254_;
                                                    }
                                                    let _e3575_ = phi_8320_;
                                                    let _e3577_ = phi_6230_;
                                                    let _e3579_ = phi_6231_;
                                                    let _e3581_ = phi_6232_;
                                                    let _e3583_ = phi_6233_;
                                                    let _e3585_ = phi_6234_;
                                                    let _e3587_ = phi_6235_;
                                                    let _e3589_ = phi_6236_;
                                                    let _e3591_ = phi_6237_;
                                                    let _e3593_ = phi_6238_;
                                                    let _e3595_ = phi_6239_;
                                                    phi_8319_ = _e3575_;
                                                    phi_6240_ = _e3577_;
                                                    phi_6241_ = _e3579_;
                                                    phi_6242_ = _e3581_;
                                                    phi_6243_ = _e3583_;
                                                    phi_6244_ = _e3585_;
                                                    phi_6245_ = _e3587_;
                                                    phi_6246_ = _e3589_;
                                                    phi_6247_ = _e3591_;
                                                    phi_6248_ = _e3593_;
                                                    phi_6249_ = _e3595_;
                                                } else {
                                                    phi_8319_ = _e2628_;
                                                    phi_6240_ = _e2630_;
                                                    phi_6241_ = _e2632_;
                                                    phi_6242_ = _e2634_;
                                                    phi_6243_ = _e2636_;
                                                    phi_6244_ = _e2638_;
                                                    phi_6245_ = _e2640_;
                                                    phi_6246_ = _e2642_;
                                                    phi_6247_ = _e2644_;
                                                    phi_6248_ = _e2646_;
                                                    phi_6249_ = _e2648_;
                                                }
                                                let _e3597_ = phi_8319_;
                                                let _e3599_ = phi_6240_;
                                                let _e3601_ = phi_6241_;
                                                let _e3603_ = phi_6242_;
                                                let _e3605_ = phi_6243_;
                                                let _e3607_ = phi_6244_;
                                                let _e3609_ = phi_6245_;
                                                let _e3611_ = phi_6246_;
                                                let _e3613_ = phi_6247_;
                                                let _e3615_ = phi_6248_;
                                                let _e3617_ = phi_6249_;
                                                phi_8318_ = _e3597_;
                                                phi_1683_ = _e3599_;
                                                phi_1686_ = _e3601_;
                                                phi_1688_ = _e3603_;
                                                phi_1690_ = _e3605_;
                                                phi_1692_ = _e3607_;
                                                phi_1694_ = _e3609_;
                                                phi_1696_ = _e3611_;
                                                phi_1698_ = _e3613_;
                                                phi_1700_ = _e3615_;
                                                phi_1702_ = _e3617_;
                                                phi_1704_ = (_e1026_ + 1u);
                                            } else {
                                                phi_8318_ = _e1004_;
                                                phi_1683_ = vec4<f32>();
                                                phi_1686_ = vec4<f32>();
                                                phi_1688_ = vec4<f32>();
                                                phi_1690_ = vec4<f32>();
                                                phi_1692_ = vec4<f32>();
                                                phi_1694_ = vec4<f32>();
                                                phi_1696_ = vec4<f32>();
                                                phi_1698_ = vec4<f32>();
                                                phi_1700_ = vec4<f32>();
                                                phi_1702_ = vec4<f32>();
                                                phi_1704_ = u32();
                                            }
                                            let _e3620_ = phi_8318_;
                                            let _e3622_ = phi_1683_;
                                            let _e3624_ = phi_1686_;
                                            let _e3626_ = phi_1688_;
                                            let _e3628_ = phi_1690_;
                                            let _e3630_ = phi_1692_;
                                            let _e3632_ = phi_1694_;
                                            let _e3634_ = phi_1696_;
                                            let _e3636_ = phi_1698_;
                                            let _e3638_ = phi_1700_;
                                            let _e3640_ = phi_1702_;
                                            let _e3642_ = phi_1704_;
                                            phi_7886_ = _e3620_;
                                            phi_1682_ = _e3622_;
                                            phi_1685_ = _e3624_;
                                            phi_1687_ = _e3626_;
                                            phi_1689_ = _e3628_;
                                            phi_1691_ = _e3630_;
                                            phi_1693_ = _e3632_;
                                            phi_1695_ = _e3634_;
                                            phi_1697_ = _e3636_;
                                            phi_1699_ = _e3638_;
                                            phi_1701_ = _e3640_;
                                            phi_1703_ = _e3642_;
                                            phi_8317_ = _e3620_;
                                            if !(_e1027_) {
                                                break;
                                            }
                                        }
                                        let _e3645_ = phi_8317_;
                                        phi_8374_ = _e3645_;
                                        if _e3645_ {
                                            break;
                                        }
                                        if _e330_ {
                                            if (_e130_ == 2u) {
                                                let _e4294_ = (_e513_ * select(6u, 3u, _e123_));
                                                let _e4295_ = (_e4294_ < _e94_);
                                                if _e4295_ {
                                                    if _e4295_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    let _e4299_ = local_20_;
                                                    outputs.member[_e4294_] = _e4299_;
                                                }
                                                let _e4300_ = (_e4294_ + 1u);
                                                let _e4301_ = (_e4300_ < _e94_);
                                                if _e4301_ {
                                                    if _e4301_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    let _e4305_ = local_21_;
                                                    outputs.member[_e4300_] = _e4305_;
                                                }
                                                let _e4306_ = (_e4294_ + 2u);
                                                let _e4307_ = (_e4306_ < _e94_);
                                                if _e4307_ {
                                                    if _e4307_ {
                                                    } else {
                                                        phi_8374_ = true;
                                                        break;
                                                    }
                                                    let _e4311_ = local_22_;
                                                    outputs.member[_e4306_] = _e4311_;
                                                }
                                                if _e123_ {
                                                } else {
                                                    let _e4312_ = (_e4294_ + 3u);
                                                    let _e4313_ = (_e4312_ < _e94_);
                                                    if _e4313_ {
                                                        if _e4313_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e4317_ = local_23_;
                                                        outputs.member[_e4312_] = _e4317_;
                                                    }
                                                    let _e4318_ = (_e4294_ + 4u);
                                                    let _e4319_ = (_e4318_ < _e94_);
                                                    if _e4319_ {
                                                        if _e4319_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e4323_ = local_24_;
                                                        outputs.member[_e4318_] = _e4323_;
                                                    }
                                                    let _e4324_ = (_e4294_ + 5u);
                                                    let _e4325_ = (_e4324_ < _e94_);
                                                    if _e4325_ {
                                                        if _e4325_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e4329_ = local_25_;
                                                        outputs.member[_e4324_] = _e4329_;
                                                    }
                                                }
                                            } else {
                                                let _e3661_ = local;
                                                let _e3666_ = local_1_;
                                                let _e3671_ = local_2_;
                                                let _e3676_ = local_3_;
                                                let _e3685_ = local_4_;
                                                let _e3690_ = local_5_;
                                                let _e3695_ = local_6_;
                                                let _e3700_ = local_7_;
                                                let _e3707_ = bitcast<u32>((((_e189_.x * _e927_.member.x) + (_e175_.x * _e3661_.x)) + (_e182_.x * _e3685_.x)));
                                                let _e3708_ = (_e3707_ & 2139095040u);
                                                if (_e3708_ == 2139095040u) {
                                                    phi_6381_ = true;
                                                } else {
                                                    phi_6381_ = (_e3708_ == 0u);
                                                }
                                                let _e3712_ = phi_6381_;
                                                let _e3714_ = bitcast<f32>(select(_e3707_, 0u, _e3712_));
                                                let _e3715_ = bitcast<u32>((((_e189_.y * _e927_.member.y) + (_e175_.y * _e3666_.y)) + (_e182_.y * _e3690_.y)));
                                                let _e3716_ = (_e3715_ & 2139095040u);
                                                if (_e3716_ == 2139095040u) {
                                                    phi_6397_ = true;
                                                } else {
                                                    phi_6397_ = (_e3716_ == 0u);
                                                }
                                                let _e3720_ = phi_6397_;
                                                let _e3722_ = bitcast<f32>(select(_e3715_, 0u, _e3720_));
                                                let _e3723_ = bitcast<u32>((((_e189_.z * _e927_.member.z) + (_e175_.z * _e3671_.z)) + (_e182_.z * _e3695_.z)));
                                                let _e3724_ = (_e3723_ & 2139095040u);
                                                if (_e3724_ == 2139095040u) {
                                                    phi_6413_ = true;
                                                } else {
                                                    phi_6413_ = (_e3724_ == 0u);
                                                }
                                                let _e3728_ = phi_6413_;
                                                let _e3730_ = bitcast<f32>(select(_e3723_, 0u, _e3728_));
                                                let _e3731_ = bitcast<u32>((((_e189_.w * _e927_.member.w) + (_e175_.w * _e3676_.w)) + (_e182_.w * _e3700_.w)));
                                                let _e3732_ = (_e3731_ & 2139095040u);
                                                if (_e3732_ == 2139095040u) {
                                                    phi_6429_ = true;
                                                } else {
                                                    phi_6429_ = (_e3732_ == 0u);
                                                }
                                                let _e3736_ = phi_6429_;
                                                let _e3738_ = bitcast<f32>(select(_e3731_, 0u, _e3736_));
                                                let _e3739_ = (_e513_ * _e131_);
                                                if _e123_ {
                                                    let _e4158_ = bitcast<u32>(_e3714_);
                                                    let _e4159_ = (_e4158_ & 2139095040u);
                                                    if (_e4159_ == 2139095040u) {
                                                        phi_6449_ = true;
                                                    } else {
                                                        phi_6449_ = (_e4159_ == 0u);
                                                    }
                                                    let _e4163_ = phi_6449_;
                                                    let _e4165_ = bitcast<f32>(select(_e4158_, 0u, _e4163_));
                                                    let _e4166_ = bitcast<u32>(_e3722_);
                                                    let _e4167_ = (_e4166_ & 2139095040u);
                                                    if (_e4167_ == 2139095040u) {
                                                        phi_6465_ = true;
                                                    } else {
                                                        phi_6465_ = (_e4167_ == 0u);
                                                    }
                                                    let _e4171_ = phi_6465_;
                                                    let _e4173_ = bitcast<f32>(select(_e4166_, 0u, _e4171_));
                                                    let _e4174_ = bitcast<u32>(_e3730_);
                                                    let _e4175_ = (_e4174_ & 2139095040u);
                                                    if (_e4175_ == 2139095040u) {
                                                        phi_6481_ = true;
                                                    } else {
                                                        phi_6481_ = (_e4175_ == 0u);
                                                    }
                                                    let _e4179_ = phi_6481_;
                                                    let _e4181_ = bitcast<f32>(select(_e4174_, 0u, _e4179_));
                                                    let _e4182_ = bitcast<u32>(_e3738_);
                                                    let _e4183_ = (_e4182_ & 2139095040u);
                                                    if (_e4183_ == 2139095040u) {
                                                        phi_6497_ = true;
                                                    } else {
                                                        phi_6497_ = (_e4183_ == 0u);
                                                    }
                                                    let _e4187_ = phi_6497_;
                                                    let _e4189_ = bitcast<f32>(select(_e4182_, 0u, _e4187_));
                                                    let _e4234_ = bitcast<u32>((((_e196_.x * _e4165_) + (_e203_.x * _e4173_)) + ((_e210_.x * _e4181_) + (_e217_.x * _e4189_))));
                                                    let _e4235_ = (_e4234_ & 2139095040u);
                                                    if (_e4235_ == 2139095040u) {
                                                        phi_6557_ = true;
                                                    } else {
                                                        phi_6557_ = (_e4235_ == 0u);
                                                    }
                                                    let _e4239_ = phi_6557_;
                                                    let _e4242_ = bitcast<u32>((((_e196_.y * _e4165_) + (_e203_.y * _e4173_)) + ((_e210_.y * _e4181_) + (_e217_.y * _e4189_))));
                                                    let _e4243_ = (_e4242_ & 2139095040u);
                                                    if (_e4243_ == 2139095040u) {
                                                        phi_6573_ = true;
                                                    } else {
                                                        phi_6573_ = (_e4243_ == 0u);
                                                    }
                                                    let _e4247_ = phi_6573_;
                                                    let _e4250_ = bitcast<u32>((((_e196_.z * _e4165_) + (_e203_.z * _e4173_)) + ((_e210_.z * _e4181_) + (_e217_.z * _e4189_))));
                                                    let _e4251_ = (_e4250_ & 2139095040u);
                                                    if (_e4251_ == 2139095040u) {
                                                        phi_6589_ = true;
                                                    } else {
                                                        phi_6589_ = (_e4251_ == 0u);
                                                    }
                                                    let _e4255_ = phi_6589_;
                                                    let _e4258_ = bitcast<u32>((((_e196_.w * _e4165_) + (_e203_.w * _e4173_)) + ((_e210_.w * _e4181_) + (_e217_.w * _e4189_))));
                                                    let _e4259_ = (_e4258_ & 2139095040u);
                                                    if (_e4259_ == 2139095040u) {
                                                        phi_6605_ = true;
                                                    } else {
                                                        phi_6605_ = (_e4259_ == 0u);
                                                    }
                                                    let _e4263_ = phi_6605_;
                                                    let _e4267_ = (_e3739_ < _e94_);
                                                    if _e4267_ {
                                                        if _e4267_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        outputs.member[_e3739_] = vec4<f32>(bitcast<f32>(select(_e4234_, 0u, _e4239_)), bitcast<f32>(select(_e4242_, 0u, _e4247_)), bitcast<f32>(select(_e4250_, 0u, _e4255_)), bitcast<f32>(select(_e4258_, 0u, _e4263_)));
                                                    }
                                                } else {
                                                    let _e3749_ = local_8_;
                                                    let _e3753_ = local_9_;
                                                    let _e3757_ = local_10_;
                                                    let _e3761_ = local_11_;
                                                    let _e3769_ = local_12_;
                                                    let _e3773_ = local_13_;
                                                    let _e3777_ = local_14_;
                                                    let _e3781_ = local_15_;
                                                    let _e3788_ = bitcast<u32>((((_e189_.x * _e927_.member_1_.x) + (_e175_.x * _e3749_.x)) + (_e182_.x * _e3769_.x)));
                                                    let _e3789_ = (_e3788_ & 2139095040u);
                                                    if (_e3789_ == 2139095040u) {
                                                        phi_6676_ = true;
                                                    } else {
                                                        phi_6676_ = (_e3789_ == 0u);
                                                    }
                                                    let _e3793_ = phi_6676_;
                                                    let _e3796_ = bitcast<u32>((((_e189_.y * _e927_.member_1_.y) + (_e175_.y * _e3753_.y)) + (_e182_.y * _e3773_.y)));
                                                    let _e3797_ = (_e3796_ & 2139095040u);
                                                    if (_e3797_ == 2139095040u) {
                                                        phi_6692_ = true;
                                                    } else {
                                                        phi_6692_ = (_e3797_ == 0u);
                                                    }
                                                    let _e3801_ = phi_6692_;
                                                    let _e3804_ = bitcast<u32>((((_e189_.z * _e927_.member_1_.z) + (_e175_.z * _e3757_.z)) + (_e182_.z * _e3777_.z)));
                                                    let _e3805_ = (_e3804_ & 2139095040u);
                                                    if (_e3805_ == 2139095040u) {
                                                        phi_6708_ = true;
                                                    } else {
                                                        phi_6708_ = (_e3805_ == 0u);
                                                    }
                                                    let _e3809_ = phi_6708_;
                                                    let _e3812_ = bitcast<u32>((((_e189_.w * _e927_.member_1_.w) + (_e175_.w * _e3761_.w)) + (_e182_.w * _e3781_.w)));
                                                    let _e3813_ = (_e3812_ & 2139095040u);
                                                    if (_e3813_ == 2139095040u) {
                                                        phi_6724_ = true;
                                                    } else {
                                                        phi_6724_ = (_e3813_ == 0u);
                                                    }
                                                    let _e3817_ = phi_6724_;
                                                    let _e3820_ = bitcast<u32>(_e3714_);
                                                    let _e3821_ = (_e3820_ & 2139095040u);
                                                    if (_e3821_ == 2139095040u) {
                                                        phi_6740_ = true;
                                                    } else {
                                                        phi_6740_ = (_e3821_ == 0u);
                                                    }
                                                    let _e3825_ = phi_6740_;
                                                    let _e3827_ = bitcast<f32>(select(_e3820_, 0u, _e3825_));
                                                    let _e3828_ = bitcast<u32>(_e3722_);
                                                    let _e3829_ = (_e3828_ & 2139095040u);
                                                    if (_e3829_ == 2139095040u) {
                                                        phi_6756_ = true;
                                                    } else {
                                                        phi_6756_ = (_e3829_ == 0u);
                                                    }
                                                    let _e3833_ = phi_6756_;
                                                    let _e3835_ = bitcast<f32>(select(_e3828_, 0u, _e3833_));
                                                    let _e3836_ = bitcast<u32>(_e3730_);
                                                    let _e3837_ = (_e3836_ & 2139095040u);
                                                    if (_e3837_ == 2139095040u) {
                                                        phi_6772_ = true;
                                                    } else {
                                                        phi_6772_ = (_e3837_ == 0u);
                                                    }
                                                    let _e3841_ = phi_6772_;
                                                    let _e3843_ = bitcast<f32>(select(_e3836_, 0u, _e3841_));
                                                    let _e3844_ = bitcast<u32>(_e3738_);
                                                    let _e3845_ = (_e3844_ & 2139095040u);
                                                    if (_e3845_ == 2139095040u) {
                                                        phi_6788_ = true;
                                                    } else {
                                                        phi_6788_ = (_e3845_ == 0u);
                                                    }
                                                    let _e3849_ = phi_6788_;
                                                    let _e3851_ = bitcast<f32>(select(_e3844_, 0u, _e3849_));
                                                    let _e3896_ = bitcast<u32>((((_e196_.x * _e3827_) + (_e203_.x * _e3835_)) + ((_e210_.x * _e3843_) + (_e217_.x * _e3851_))));
                                                    let _e3897_ = (_e3896_ & 2139095040u);
                                                    if (_e3897_ == 2139095040u) {
                                                        phi_6848_ = true;
                                                    } else {
                                                        phi_6848_ = (_e3897_ == 0u);
                                                    }
                                                    let _e3901_ = phi_6848_;
                                                    let _e3903_ = bitcast<f32>(select(_e3896_, 0u, _e3901_));
                                                    let _e3904_ = bitcast<u32>((((_e196_.y * _e3827_) + (_e203_.y * _e3835_)) + ((_e210_.y * _e3843_) + (_e217_.y * _e3851_))));
                                                    let _e3905_ = (_e3904_ & 2139095040u);
                                                    if (_e3905_ == 2139095040u) {
                                                        phi_6864_ = true;
                                                    } else {
                                                        phi_6864_ = (_e3905_ == 0u);
                                                    }
                                                    let _e3909_ = phi_6864_;
                                                    let _e3911_ = bitcast<f32>(select(_e3904_, 0u, _e3909_));
                                                    let _e3912_ = bitcast<u32>((((_e196_.z * _e3827_) + (_e203_.z * _e3835_)) + ((_e210_.z * _e3843_) + (_e217_.z * _e3851_))));
                                                    let _e3913_ = (_e3912_ & 2139095040u);
                                                    if (_e3913_ == 2139095040u) {
                                                        phi_6880_ = true;
                                                    } else {
                                                        phi_6880_ = (_e3913_ == 0u);
                                                    }
                                                    let _e3917_ = phi_6880_;
                                                    let _e3919_ = bitcast<f32>(select(_e3912_, 0u, _e3917_));
                                                    let _e3920_ = bitcast<u32>((((_e196_.w * _e3827_) + (_e203_.w * _e3835_)) + ((_e210_.w * _e3843_) + (_e217_.w * _e3851_))));
                                                    let _e3921_ = (_e3920_ & 2139095040u);
                                                    if (_e3921_ == 2139095040u) {
                                                        phi_6896_ = true;
                                                    } else {
                                                        phi_6896_ = (_e3921_ == 0u);
                                                    }
                                                    let _e3925_ = phi_6896_;
                                                    let _e3927_ = bitcast<f32>(select(_e3920_, 0u, _e3925_));
                                                    let _e3929_ = bitcast<u32>(bitcast<f32>(select(_e3788_, 0u, _e3793_)));
                                                    let _e3930_ = (_e3929_ & 2139095040u);
                                                    if (_e3930_ == 2139095040u) {
                                                        phi_6913_ = true;
                                                    } else {
                                                        phi_6913_ = (_e3930_ == 0u);
                                                    }
                                                    let _e3934_ = phi_6913_;
                                                    let _e3936_ = bitcast<f32>(select(_e3929_, 0u, _e3934_));
                                                    let _e3937_ = bitcast<u32>(bitcast<f32>(select(_e3796_, 0u, _e3801_)));
                                                    let _e3938_ = (_e3937_ & 2139095040u);
                                                    if (_e3938_ == 2139095040u) {
                                                        phi_6929_ = true;
                                                    } else {
                                                        phi_6929_ = (_e3938_ == 0u);
                                                    }
                                                    let _e3942_ = phi_6929_;
                                                    let _e3944_ = bitcast<f32>(select(_e3937_, 0u, _e3942_));
                                                    let _e3945_ = bitcast<u32>(bitcast<f32>(select(_e3804_, 0u, _e3809_)));
                                                    let _e3946_ = (_e3945_ & 2139095040u);
                                                    if (_e3946_ == 2139095040u) {
                                                        phi_6945_ = true;
                                                    } else {
                                                        phi_6945_ = (_e3946_ == 0u);
                                                    }
                                                    let _e3950_ = phi_6945_;
                                                    let _e3952_ = bitcast<f32>(select(_e3945_, 0u, _e3950_));
                                                    let _e3953_ = bitcast<u32>(bitcast<f32>(select(_e3812_, 0u, _e3817_)));
                                                    let _e3954_ = (_e3953_ & 2139095040u);
                                                    if (_e3954_ == 2139095040u) {
                                                        phi_6961_ = true;
                                                    } else {
                                                        phi_6961_ = (_e3954_ == 0u);
                                                    }
                                                    let _e3958_ = phi_6961_;
                                                    let _e3960_ = bitcast<f32>(select(_e3953_, 0u, _e3958_));
                                                    let _e3989_ = bitcast<u32>((((_e196_.x * _e3936_) + (_e203_.x * _e3944_)) + ((_e210_.x * _e3952_) + (_e217_.x * _e3960_))));
                                                    let _e3990_ = (_e3989_ & 2139095040u);
                                                    if (_e3990_ == 2139095040u) {
                                                        phi_7021_ = true;
                                                    } else {
                                                        phi_7021_ = (_e3990_ == 0u);
                                                    }
                                                    let _e3994_ = phi_7021_;
                                                    let _e3996_ = bitcast<f32>(select(_e3989_, 0u, _e3994_));
                                                    let _e3997_ = bitcast<u32>((((_e196_.y * _e3936_) + (_e203_.y * _e3944_)) + ((_e210_.y * _e3952_) + (_e217_.y * _e3960_))));
                                                    let _e3998_ = (_e3997_ & 2139095040u);
                                                    if (_e3998_ == 2139095040u) {
                                                        phi_7037_ = true;
                                                    } else {
                                                        phi_7037_ = (_e3998_ == 0u);
                                                    }
                                                    let _e4002_ = phi_7037_;
                                                    let _e4004_ = bitcast<f32>(select(_e3997_, 0u, _e4002_));
                                                    let _e4005_ = bitcast<u32>((((_e196_.z * _e3936_) + (_e203_.z * _e3944_)) + ((_e210_.z * _e3952_) + (_e217_.z * _e3960_))));
                                                    let _e4006_ = (_e4005_ & 2139095040u);
                                                    if (_e4006_ == 2139095040u) {
                                                        phi_7053_ = true;
                                                    } else {
                                                        phi_7053_ = (_e4006_ == 0u);
                                                    }
                                                    let _e4010_ = phi_7053_;
                                                    let _e4012_ = bitcast<f32>(select(_e4005_, 0u, _e4010_));
                                                    let _e4013_ = bitcast<u32>((((_e196_.w * _e3936_) + (_e203_.w * _e3944_)) + ((_e210_.w * _e3952_) + (_e217_.w * _e3960_))));
                                                    let _e4014_ = (_e4013_ & 2139095040u);
                                                    if (_e4014_ == 2139095040u) {
                                                        phi_7069_ = true;
                                                    } else {
                                                        phi_7069_ = (_e4014_ == 0u);
                                                    }
                                                    let _e4018_ = phi_7069_;
                                                    let _e4020_ = bitcast<f32>(select(_e4013_, 0u, _e4018_));
                                                    let _e4022_ = bitcast<u32>(_e224_.x);
                                                    let _e4023_ = (_e4022_ & 2139095040u);
                                                    let _e4024_ = (_e4023_ == 2139095040u);
                                                    if _e4024_ {
                                                        if ((_e4022_ & 2147483647u) > 2139095040u) {
                                                            phi_7141_ = 0f;
                                                        } else {
                                                            if ((_e4022_ & 2147483648u) == 0u) {
                                                                phi_7140_ = 2f;
                                                            } else {
                                                                phi_7140_ = 0f;
                                                            }
                                                            let _e4041_ = phi_7140_;
                                                            phi_7141_ = _e4041_;
                                                        }
                                                        let _e4043_ = phi_7141_;
                                                        phi_7200_ = _e4043_;
                                                    } else {
                                                        if (_e224_.x < 0f) {
                                                            phi_7199_ = 0f;
                                                        } else {
                                                            if (_e224_.x > 2f) {
                                                                phi_7198_ = 2f;
                                                            } else {
                                                                if _e4024_ {
                                                                    phi_7192_ = true;
                                                                } else {
                                                                    phi_7192_ = (_e4023_ == 0u);
                                                                }
                                                                let _e4029_ = phi_7192_;
                                                                phi_7198_ = bitcast<f32>(select(_e4022_, 0u, _e4029_));
                                                            }
                                                            let _e4033_ = phi_7198_;
                                                            phi_7199_ = _e4033_;
                                                        }
                                                        let _e4035_ = phi_7199_;
                                                        phi_7200_ = _e4035_;
                                                    }
                                                    let _e4045_ = phi_7200_;
                                                    if (_e4045_ <= 0f) {
                                                        phi_7369_ = type_20_(vec4<f32>(_e3903_, _e3911_, _e3919_, _e3927_), vec4<f32>(_e3996_, _e4004_, _e4012_, _e4020_));
                                                    } else {
                                                        let _e4051_ = ((_e3903_ + _e3996_) * 0.5f);
                                                        let _e4052_ = ((_e3911_ + _e4004_) * 0.5f);
                                                        let _e4053_ = ((_e3919_ + _e4012_) * 0.5f);
                                                        let _e4054_ = ((_e3927_ + _e4020_) * 0.5f);
                                                        let _e4067_ = bitcast<u32>((_e3903_ + ((_e4051_ - _e3903_) * _e4045_)));
                                                        let _e4068_ = (_e4067_ & 2139095040u);
                                                        if (_e4068_ == 2139095040u) {
                                                            phi_7236_ = true;
                                                        } else {
                                                            phi_7236_ = (_e4068_ == 0u);
                                                        }
                                                        let _e4072_ = phi_7236_;
                                                        let _e4075_ = bitcast<u32>((_e3911_ + ((_e4052_ - _e3911_) * _e4045_)));
                                                        let _e4076_ = (_e4075_ & 2139095040u);
                                                        if (_e4076_ == 2139095040u) {
                                                            phi_7252_ = true;
                                                        } else {
                                                            phi_7252_ = (_e4076_ == 0u);
                                                        }
                                                        let _e4080_ = phi_7252_;
                                                        let _e4083_ = bitcast<u32>((_e3919_ + ((_e4053_ - _e3919_) * _e4045_)));
                                                        let _e4084_ = (_e4083_ & 2139095040u);
                                                        if (_e4084_ == 2139095040u) {
                                                            phi_7268_ = true;
                                                        } else {
                                                            phi_7268_ = (_e4084_ == 0u);
                                                        }
                                                        let _e4088_ = phi_7268_;
                                                        let _e4091_ = bitcast<u32>((_e3927_ + ((_e4054_ - _e3927_) * _e4045_)));
                                                        let _e4092_ = (_e4091_ & 2139095040u);
                                                        if (_e4092_ == 2139095040u) {
                                                            phi_7284_ = true;
                                                        } else {
                                                            phi_7284_ = (_e4092_ == 0u);
                                                        }
                                                        let _e4096_ = phi_7284_;
                                                        let _e4112_ = bitcast<u32>((_e3996_ + ((_e4051_ - _e3996_) * _e4045_)));
                                                        let _e4113_ = (_e4112_ & 2139095040u);
                                                        if (_e4113_ == 2139095040u) {
                                                            phi_7313_ = true;
                                                        } else {
                                                            phi_7313_ = (_e4113_ == 0u);
                                                        }
                                                        let _e4117_ = phi_7313_;
                                                        let _e4120_ = bitcast<u32>((_e4004_ + ((_e4052_ - _e4004_) * _e4045_)));
                                                        let _e4121_ = (_e4120_ & 2139095040u);
                                                        if (_e4121_ == 2139095040u) {
                                                            phi_7329_ = true;
                                                        } else {
                                                            phi_7329_ = (_e4121_ == 0u);
                                                        }
                                                        let _e4125_ = phi_7329_;
                                                        let _e4128_ = bitcast<u32>((_e4012_ + ((_e4053_ - _e4012_) * _e4045_)));
                                                        let _e4129_ = (_e4128_ & 2139095040u);
                                                        if (_e4129_ == 2139095040u) {
                                                            phi_7345_ = true;
                                                        } else {
                                                            phi_7345_ = (_e4129_ == 0u);
                                                        }
                                                        let _e4133_ = phi_7345_;
                                                        let _e4136_ = bitcast<u32>((_e4020_ + ((_e4054_ - _e4020_) * _e4045_)));
                                                        let _e4137_ = (_e4136_ & 2139095040u);
                                                        if (_e4137_ == 2139095040u) {
                                                            phi_7361_ = true;
                                                        } else {
                                                            phi_7361_ = (_e4137_ == 0u);
                                                        }
                                                        let _e4141_ = phi_7361_;
                                                        phi_7369_ = type_20_(vec4<f32>(bitcast<f32>(select(_e4067_, 0u, _e4072_)), bitcast<f32>(select(_e4075_, 0u, _e4080_)), bitcast<f32>(select(_e4083_, 0u, _e4088_)), bitcast<f32>(select(_e4091_, 0u, _e4096_))), vec4<f32>(bitcast<f32>(select(_e4112_, 0u, _e4117_)), bitcast<f32>(select(_e4120_, 0u, _e4125_)), bitcast<f32>(select(_e4128_, 0u, _e4133_)), bitcast<f32>(select(_e4136_, 0u, _e4141_))));
                                                    }
                                                    let _e4148_ = phi_7369_;
                                                    let _e4151_ = (_e3739_ < _e94_);
                                                    if _e4151_ {
                                                        if _e4151_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        outputs.member[_e3739_] = _e4148_.member;
                                                    }
                                                    let _e4154_ = (_e3739_ + 1u);
                                                    let _e4155_ = (_e4154_ < _e94_);
                                                    if _e4155_ {
                                                        if _e4155_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        outputs.member[_e4154_] = _e4148_.member_1_;
                                                    }
                                                }
                                                if ((_e121_ & 2u) != 0u) {
                                                    let _e4270_ = (_e513_ * _e132_);
                                                    let _e4271_ = (_e4270_ < _e96_);
                                                    if _e4271_ {
                                                        if _e4271_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e4275_ = local_16_;
                                                        aux_outputs.member[_e4270_] = _e4275_;
                                                    }
                                                    let _e4276_ = (_e4270_ + 1u);
                                                    let _e4277_ = (_e4276_ < _e96_);
                                                    if _e4277_ {
                                                        if _e4277_ {
                                                        } else {
                                                            phi_8374_ = true;
                                                            break;
                                                        }
                                                        let _e4281_ = local_17_;
                                                        aux_outputs.member[_e4276_] = _e4281_;
                                                    }
                                                    if _e123_ {
                                                    } else {
                                                        let _e4282_ = (_e4270_ + 2u);
                                                        let _e4283_ = (_e4282_ < _e96_);
                                                        if _e4283_ {
                                                            if _e4283_ {
                                                            } else {
                                                                phi_8374_ = true;
                                                                break;
                                                            }
                                                            let _e4287_ = local_18_;
                                                            aux_outputs.member[_e4282_] = _e4287_;
                                                        }
                                                        let _e4288_ = (_e4270_ + 3u);
                                                        let _e4289_ = (_e4288_ < _e96_);
                                                        if _e4289_ {
                                                            if _e4289_ {
                                                            } else {
                                                                phi_8374_ = true;
                                                                break;
                                                            }
                                                            let _e4293_ = local_19_;
                                                            aux_outputs.member[_e4288_] = _e4293_;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        phi_8375_ = _e3645_;
                                        let _e5081_ = local_42_;
                                        phi_505_ = _e5081_;
                                        let _e5084_ = local_43_;
                                        phi_508_ = _e5084_;
                                        let _e5087_ = local_44_;
                                        phi_510_ = _e5087_;
                                        let _e5090_ = local_45_;
                                        phi_512_ = _e5090_;
                                        phi_514_ = (_e326_ + 1u);
                                    } else {
                                        phi_8375_ = _e316_;
                                        phi_505_ = vec4<f32>();
                                        phi_508_ = vec4<f32>();
                                        phi_510_ = vec4<f32>();
                                        phi_512_ = vec4<f32>();
                                        phi_514_ = u32();
                                    }
                                    let _e4332_ = phi_8375_;
                                    let _e4334_ = phi_505_;
                                    let _e4336_ = phi_508_;
                                    let _e4338_ = phi_510_;
                                    let _e4340_ = phi_512_;
                                    let _e4342_ = phi_514_;
                                    phi_7936_ = _e4332_;
                                    phi_504_ = _e4334_;
                                    phi_507_ = _e4336_;
                                    phi_509_ = _e4338_;
                                    phi_511_ = _e4340_;
                                    phi_513_ = _e4342_;
                                    phi_8374_ = _e4332_;
                                    if !(_e327_) {
                                        break;
                                    }
                                }
                                let _e4345_ = phi_8374_;
                                if _e4345_ {
                                    break;
                                }
                                if (_e98_ == 0u) {
                                    let _e4348_ = (_e270_ + (_e285_ * 4u));
                                    let _e4350_ = local_26_;
                                    let _e4352_ = bitcast<u32>(_e4350_.x);
                                    let _e4353_ = (_e4352_ & 2139095040u);
                                    if (_e4353_ == 2139095040u) {
                                        phi_7461_ = true;
                                    } else {
                                        phi_7461_ = (_e4353_ == 0u);
                                    }
                                    let _e4357_ = phi_7461_;
                                    let _e4361_ = local_27_;
                                    let _e4363_ = bitcast<u32>(_e4361_.y);
                                    let _e4364_ = (_e4363_ & 2139095040u);
                                    if (_e4364_ == 2139095040u) {
                                        phi_7478_ = true;
                                    } else {
                                        phi_7478_ = (_e4364_ == 0u);
                                    }
                                    let _e4368_ = phi_7478_;
                                    let _e4372_ = local_28_;
                                    let _e4374_ = bitcast<u32>(_e4372_.z);
                                    let _e4375_ = (_e4374_ & 2139095040u);
                                    if (_e4375_ == 2139095040u) {
                                        phi_7495_ = true;
                                    } else {
                                        phi_7495_ = (_e4375_ == 0u);
                                    }
                                    let _e4379_ = phi_7495_;
                                    let _e4383_ = local_29_;
                                    let _e4385_ = bitcast<u32>(_e4383_.w);
                                    let _e4386_ = (_e4385_ & 2139095040u);
                                    if (_e4386_ == 2139095040u) {
                                        phi_7512_ = true;
                                    } else {
                                        phi_7512_ = (_e4386_ == 0u);
                                    }
                                    let _e4390_ = phi_7512_;
                                    let _e4394_ = (_e4348_ < _e92_);
                                    if _e4394_ {
                                        if _e4394_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4348_] = vec4<f32>(bitcast<f32>(select(_e4352_, 0u, _e4357_)), bitcast<f32>(select(_e4363_, 0u, _e4368_)), bitcast<f32>(select(_e4374_, 0u, _e4379_)), bitcast<f32>(select(_e4385_, 0u, _e4390_)));
                                    }
                                    let _e4397_ = (_e4348_ + 1u);
                                    let _e4399_ = local_30_;
                                    let _e4401_ = bitcast<u32>(_e4399_.x);
                                    let _e4402_ = (_e4401_ & 2139095040u);
                                    if (_e4402_ == 2139095040u) {
                                        phi_7541_ = true;
                                    } else {
                                        phi_7541_ = (_e4402_ == 0u);
                                    }
                                    let _e4406_ = phi_7541_;
                                    let _e4410_ = local_31_;
                                    let _e4412_ = bitcast<u32>(_e4410_.y);
                                    let _e4413_ = (_e4412_ & 2139095040u);
                                    if (_e4413_ == 2139095040u) {
                                        phi_7558_ = true;
                                    } else {
                                        phi_7558_ = (_e4413_ == 0u);
                                    }
                                    let _e4417_ = phi_7558_;
                                    let _e4421_ = local_32_;
                                    let _e4423_ = bitcast<u32>(_e4421_.z);
                                    let _e4424_ = (_e4423_ & 2139095040u);
                                    if (_e4424_ == 2139095040u) {
                                        phi_7575_ = true;
                                    } else {
                                        phi_7575_ = (_e4424_ == 0u);
                                    }
                                    let _e4428_ = phi_7575_;
                                    let _e4432_ = local_33_;
                                    let _e4434_ = bitcast<u32>(_e4432_.w);
                                    let _e4435_ = (_e4434_ & 2139095040u);
                                    if (_e4435_ == 2139095040u) {
                                        phi_7592_ = true;
                                    } else {
                                        phi_7592_ = (_e4435_ == 0u);
                                    }
                                    let _e4439_ = phi_7592_;
                                    let _e4443_ = (_e4397_ < _e92_);
                                    if _e4443_ {
                                        if _e4443_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4397_] = vec4<f32>(bitcast<f32>(select(_e4401_, 0u, _e4406_)), bitcast<f32>(select(_e4412_, 0u, _e4417_)), bitcast<f32>(select(_e4423_, 0u, _e4428_)), bitcast<f32>(select(_e4434_, 0u, _e4439_)));
                                    }
                                    if _e123_ {
                                        let _e4544_ = (_e4348_ + 2u);
                                        let _e4545_ = (_e4544_ < _e92_);
                                        if _e4545_ {
                                            if _e4545_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e4544_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e4548_ = (_e4348_ + 3u);
                                        let _e4549_ = (_e4548_ < _e92_);
                                        if _e4549_ {
                                            if _e4549_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e4548_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                    } else {
                                        let _e4446_ = (_e4348_ + 2u);
                                        let _e4448_ = local_34_;
                                        let _e4450_ = bitcast<u32>(_e4448_.x);
                                        let _e4451_ = (_e4450_ & 2139095040u);
                                        if (_e4451_ == 2139095040u) {
                                            phi_7646_ = true;
                                        } else {
                                            phi_7646_ = (_e4451_ == 0u);
                                        }
                                        let _e4455_ = phi_7646_;
                                        let _e4459_ = local_35_;
                                        let _e4461_ = bitcast<u32>(_e4459_.y);
                                        let _e4462_ = (_e4461_ & 2139095040u);
                                        if (_e4462_ == 2139095040u) {
                                            phi_7663_ = true;
                                        } else {
                                            phi_7663_ = (_e4462_ == 0u);
                                        }
                                        let _e4466_ = phi_7663_;
                                        let _e4470_ = local_36_;
                                        let _e4472_ = bitcast<u32>(_e4470_.z);
                                        let _e4473_ = (_e4472_ & 2139095040u);
                                        if (_e4473_ == 2139095040u) {
                                            phi_7680_ = true;
                                        } else {
                                            phi_7680_ = (_e4473_ == 0u);
                                        }
                                        let _e4477_ = phi_7680_;
                                        let _e4481_ = local_37_;
                                        let _e4483_ = bitcast<u32>(_e4481_.w);
                                        let _e4484_ = (_e4483_ & 2139095040u);
                                        if (_e4484_ == 2139095040u) {
                                            phi_7697_ = true;
                                        } else {
                                            phi_7697_ = (_e4484_ == 0u);
                                        }
                                        let _e4488_ = phi_7697_;
                                        let _e4492_ = (_e4446_ < _e92_);
                                        if _e4492_ {
                                            if _e4492_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e4446_] = vec4<f32>(bitcast<f32>(select(_e4450_, 0u, _e4455_)), bitcast<f32>(select(_e4461_, 0u, _e4466_)), bitcast<f32>(select(_e4472_, 0u, _e4477_)), bitcast<f32>(select(_e4483_, 0u, _e4488_)));
                                        }
                                        let _e4495_ = (_e4348_ + 3u);
                                        let _e4497_ = local_38_;
                                        let _e4499_ = bitcast<u32>(_e4497_.x);
                                        let _e4500_ = (_e4499_ & 2139095040u);
                                        if (_e4500_ == 2139095040u) {
                                            phi_7726_ = true;
                                        } else {
                                            phi_7726_ = (_e4500_ == 0u);
                                        }
                                        let _e4504_ = phi_7726_;
                                        let _e4508_ = local_39_;
                                        let _e4510_ = bitcast<u32>(_e4508_.y);
                                        let _e4511_ = (_e4510_ & 2139095040u);
                                        if (_e4511_ == 2139095040u) {
                                            phi_7743_ = true;
                                        } else {
                                            phi_7743_ = (_e4511_ == 0u);
                                        }
                                        let _e4515_ = phi_7743_;
                                        let _e4519_ = local_40_;
                                        let _e4521_ = bitcast<u32>(_e4519_.z);
                                        let _e4522_ = (_e4521_ & 2139095040u);
                                        if (_e4522_ == 2139095040u) {
                                            phi_7760_ = true;
                                        } else {
                                            phi_7760_ = (_e4522_ == 0u);
                                        }
                                        let _e4526_ = phi_7760_;
                                        let _e4530_ = local_41_;
                                        let _e4532_ = bitcast<u32>(_e4530_.w);
                                        let _e4533_ = (_e4532_ & 2139095040u);
                                        if (_e4533_ == 2139095040u) {
                                            phi_7777_ = true;
                                        } else {
                                            phi_7777_ = (_e4533_ == 0u);
                                        }
                                        let _e4537_ = phi_7777_;
                                        let _e4541_ = (_e4495_ < _e92_);
                                        if _e4541_ {
                                            if _e4541_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e4495_] = vec4<f32>(bitcast<f32>(select(_e4499_, 0u, _e4504_)), bitcast<f32>(select(_e4510_, 0u, _e4515_)), bitcast<f32>(select(_e4521_, 0u, _e4526_)), bitcast<f32>(select(_e4532_, 0u, _e4537_)));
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
fn strip_lm_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
