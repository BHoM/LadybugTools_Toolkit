/*
 * This file is part of the Buildings and Habitats object Model (BHoM)
 * Copyright (c) 2015 - 2027, the respective contributors. All rights reserved.
 *
 * Each contributor holds copyright over their respective contributions.
 * The project versioning (Git) records all such contribution source information.
 *                                           
 *                                                                              
 * The BHoM is free software: you can redistribute it and/or modify         
 * it under the terms of the GNU Lesser General Public License as published by  
 * the Free Software Foundation, either version 3.0 of the License, or          
 * (at your option) any later version.                                          
 *                                                                              
 * The BHoM is distributed in the hope that it will be useful,              
 * but WITHOUT ANY WARRANTY; without even the implied warranty of               
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the                 
 * GNU Lesser General Public License for more details.                          
 *                                                                            
 * You should have received a copy of the GNU Lesser General Public License     
 * along with this code. If not, see <https://www.gnu.org/licenses/lgpl-3.0.html>.      
 */


using BH.oM.Base;
using BH.oM.Base.Attributes;
using System.ComponentModel;

namespace BH.oM.LadybugTools
{
    [NoAutoConstructor]
    public class AnalysisPeriod : BHoMObject, ILadybugTools
    {
        [DisplayText("Start Month")]
        [Description("The start month.")]
        public virtual int StartMonth { get; set; } = 1;

        [DisplayText("Start Day")]
        [Description("The start day.")]
        public virtual int StartDay { get; set; } = 1;

        [DisplayText("Start Hour")]
        [Description("The start hour.")]
        public virtual int StartHour { get; set; } = 0;

        [DisplayText("End Month")]
        [Description("The end month.")]
        public virtual int EndMonth { get; set; } = 12;

        [DisplayText("End Day")]
        [Description("The end day.")]
        public virtual int EndDay { get; set; } = 31;

        [DisplayText("End Hour")]
        [Description("The end hour.")]
        public virtual int EndHour { get; set; } = 23;

        [DisplayText("Is Leap Year")]
        [Description("Boolean flag for whether this represents a leap year.")]
        public virtual bool IsLeapYear { get; set; } = false;

        [DisplayText("Time Step")]
        [Description("The number of timesteps per hour.")]
        public virtual int Timestep { get; set; } = 1;

        public virtual string Type { get; set; } = "AnalysisPeriod";
    }
}




